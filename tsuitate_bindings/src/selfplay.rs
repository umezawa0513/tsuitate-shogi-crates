use std::collections::{HashSet, VecDeque};
use std::time::Instant;

use numpy::ndarray::{Array1, Array2, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray4, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use shogi_core::{Color, Move, Piece, PieceKind, Square};
use shogi_legality_extended::Setting;
use tsuitate_game::{Info, csa_to_move, csa_to_piece_kind};

use crate::foul_mask2::{FoulMask2Observation, PieceTotals, foul_mask2_actions};
use crate::game_api::{ATTACK_COUNT_PIECE_KINDS, GameApi};
use crate::rl::{action_index_to_move, legal_action_indices_for_position};

// PieceKind は 14 種で、並びに同じ駒種は入らないので、並びは 14 要素までの固定長の表に
// 収まる。PlaneWriter が Copy のまま持てる。
const MAX_KIND_ORDER: usize = 14;

// Python が writer 名に載せる駒種の並び (PIECE_KINDS・DROP_KINDS に当たる)。
// 値は並びの中の index と並びの長さから作り、盤面の駒種表は Rust に持たせない。
#[derive(Clone, Copy, Debug)]
struct KindOrder {
    kinds: [Option<PieceKind>; MAX_KIND_ORDER],
    len: usize,
}

impl KindOrder {
    fn parse(text: &str) -> Result<Self, String> {
        let mut order = Self {
            kinds: [None; MAX_KIND_ORDER],
            len: 0,
        };
        for name in text.split(',') {
            let kind = csa_to_piece_kind(name)
                .map_err(|_| format!("unknown piece kind {name:?} in {text:?}"))?;
            if order.len == MAX_KIND_ORDER || order.position(kind).is_some() {
                return Err(format!("invalid piece kind order {text:?}"));
            }
            order.kinds[order.len] = Some(kind);
            order.len += 1;
        }
        Ok(order)
    }

    // 並びの中の index。並びに無い駒種は None。
    fn position(&self, kind: PieceKind) -> Option<usize> {
        self.kinds[..self.len]
            .iter()
            .position(|candidate| *candidate == Some(kind))
    }

    // (index + 1) / 並びの長さ。Python は f64 で計算して float32 の配列へ代入するので、
    // 呼び出し側も f64 のまま足し引きしてから f32 にする。
    fn ratio(&self, index: usize) -> f64 {
        (index + 1) as f64 / self.len as f64
    }
}

#[derive(Clone, Copy, Debug)]
enum PlaneWriter {
    Board(PieceKind),
    InfoCheck,
    SelfLastCheck,
    PiecePosition,
    MoveProgress,
    Attack(PieceKind),
    AttackAtLeast(u8),
    HandAtLeast(PieceKind, u8),
    OpponentFoulAtLeast(u8),
    SelfFoulAtLeast(u8),
    OpponentLastTurnFoul,
    LastRealTo(PieceKind),
    Capture(PieceKind),
    LastFoulFrom,
    LastFoulTo,
    LastFoulDrop,
    PlayerColor,
    LastRealFrom,
    MyCapture(PieceKind),
    LastRealToPromoted(PieceKind),
    LastFoulMove,
    CaptureKinded(KindOrder),
    LastRealMoveWithPromotion(KindOrder, KindOrder),
    MyCaptureKinded(KindOrder),
    KingCandidate,
    LastFoulMoveNoDrop,
    KeptKingCandidateCertain,
    KeptKingCandidateWithFar,
    LastRealMoveNoDrop,
    KeptKingCandidateFarOnly,
    LastRealPromoted,
    // (駒種, しきい値, 両者の合計)。合計は Python が名前に載せる (Rust は盤面の駒数の表を持たない)。
    OpponentPieceAtLeast(PieceKind, u8, u8),
    LastRealDrop,
    CapturePosition,
    MyCaptureKind(PieceKind),
    LastCheckKingCandidateCertain,
    LastCheckKingCandidateFarOnly,
    LastCheckAttackNear,
    LastRealMoveByPiece(PieceKind),
    LastRealMoveToPromoted(PieceKind),
    PiecePositionNoKing,
    AttackNear,
    AttackFarUnknown,
    PremoveAttackNear,
    PremoveAttackFarUnknown,
    CaptureKind(PieceKind),
    PremoveAttackDiffMinus,
    PremoveAttackDiffPlus,
    LastRealAttackDiffPlus,
    LastRealAttackDiffMinus,
}

impl PlaneWriter {
    fn parse(value: &str) -> Result<Self, String> {
        let parts: Vec<&str> = value.split(':').collect();
        let kind = |text: &str| {
            csa_to_piece_kind(text).map_err(|_| format!("unknown piece kind {text:?}"))
        };
        let level = |text: &str| {
            text.parse::<u8>()
                .map_err(|_| format!("invalid threshold {text:?}"))
        };
        let count = |text: &str| {
            text.parse::<u8>()
                .map_err(|_| format!("invalid piece count {text:?}"))
        };
        match parts.as_slice() {
            ["board", piece] => Ok(Self::Board(kind(piece)?)),
            ["info_check"] => Ok(Self::InfoCheck),
            ["self_last_check"] => Ok(Self::SelfLastCheck),
            ["piece_pos"] => Ok(Self::PiecePosition),
            ["move_progress"] => Ok(Self::MoveProgress),
            ["attack", piece] => Ok(Self::Attack(kind(piece)?)),
            ["attack_ge", threshold] => Ok(Self::AttackAtLeast(level(threshold)?)),
            ["hand_ge", piece, threshold] => Ok(Self::HandAtLeast(kind(piece)?, level(threshold)?)),
            ["opp_foul_ge", threshold] => Ok(Self::OpponentFoulAtLeast(level(threshold)?)),
            ["self_foul_ge", threshold] => Ok(Self::SelfFoulAtLeast(level(threshold)?)),
            ["opp_last_turn_foul"] => Ok(Self::OpponentLastTurnFoul),
            ["last_real_to", piece] => Ok(Self::LastRealTo(kind(piece)?)),
            ["capture", piece] => Ok(Self::Capture(kind(piece)?)),
            ["last_foul_from"] => Ok(Self::LastFoulFrom),
            ["last_foul_to"] => Ok(Self::LastFoulTo),
            ["last_foul_drop"] => Ok(Self::LastFoulDrop),
            ["player_color"] => Ok(Self::PlayerColor),
            ["last_real_from"] => Ok(Self::LastRealFrom),
            ["my_capture", piece] => Ok(Self::MyCapture(kind(piece)?)),
            ["last_real_to_promoted", piece] => Ok(Self::LastRealToPromoted(kind(piece)?)),
            ["last_foul_move"] => Ok(Self::LastFoulMove),
            ["capture_kinded", drops] => Ok(Self::CaptureKinded(KindOrder::parse(drops)?)),
            ["last_real_move_with_promotion", pieces, drops] => {
                Ok(Self::LastRealMoveWithPromotion(
                    KindOrder::parse(pieces)?,
                    KindOrder::parse(drops)?,
                ))
            }
            ["my_capture_kinded", drops] => Ok(Self::MyCaptureKinded(KindOrder::parse(drops)?)),
            ["king_candidate"] => Ok(Self::KingCandidate),
            ["last_foul_move_no_drop"] => Ok(Self::LastFoulMoveNoDrop),
            ["kept_king_candidate_certain"] => Ok(Self::KeptKingCandidateCertain),
            ["kept_king_candidate_with_far"] => Ok(Self::KeptKingCandidateWithFar),
            ["kept_king_candidate_far_only"] => Ok(Self::KeptKingCandidateFarOnly),
            ["last_real_move_no_drop"] => Ok(Self::LastRealMoveNoDrop),
            ["last_real_promoted"] => Ok(Self::LastRealPromoted),
            ["opponent_piece_ge", piece, threshold, total] => Ok(Self::OpponentPieceAtLeast(
                kind(piece)?,
                level(threshold)?,
                count(total)?,
            )),
            ["last_real_drop"] => Ok(Self::LastRealDrop),
            ["capture_pos"] => Ok(Self::CapturePosition),
            ["my_capture_kind", piece] => Ok(Self::MyCaptureKind(kind(piece)?)),
            ["last_check_king_candidate_certain"] => Ok(Self::LastCheckKingCandidateCertain),
            ["last_check_king_candidate_far_only"] => Ok(Self::LastCheckKingCandidateFarOnly),
            ["last_check_attack_near"] => Ok(Self::LastCheckAttackNear),
            ["last_real_move_by_piece", piece] => Ok(Self::LastRealMoveByPiece(kind(piece)?)),
            ["last_real_move_to_promoted", piece] => Ok(Self::LastRealMoveToPromoted(kind(piece)?)),
            ["piece_pos_no_king"] => Ok(Self::PiecePositionNoKing),
            ["attack_near"] => Ok(Self::AttackNear),
            ["attack_far_unknown"] => Ok(Self::AttackFarUnknown),
            ["premove_attack_near"] => Ok(Self::PremoveAttackNear),
            ["premove_attack_far_unknown"] => Ok(Self::PremoveAttackFarUnknown),
            ["capture_kind", piece] => Ok(Self::CaptureKind(kind(piece)?)),
            ["premove_attack_diff_minus"] => Ok(Self::PremoveAttackDiffMinus),
            ["premove_attack_diff_plus"] => Ok(Self::PremoveAttackDiffPlus),
            ["last_real_attack_diff_plus"] => Ok(Self::LastRealAttackDiffPlus),
            ["last_real_attack_diff_minus"] => Ok(Self::LastRealAttackDiffMinus),
            _ => Err(format!("unknown observation plane writer {value:?}")),
        }
    }
}

#[derive(Clone)]
struct DriverConfig {
    initial_sfen: String,
    game_kind: u8,
    promotion_rank: u8,
    initial_fouls: i8,
    draw_move_count: u16,
    foul_mask: bool,
    // 局ごとの (先手, 後手) にマスク 2 (観測から反則と確定する手、foul_mask2.rs) を使うか。空なら全局で使わない。
    foul_mask2: Vec<[bool; 2]>,
    // マスク 2 の入力の駒の総数 (initial_sfen から数える)。
    piece_totals: PieceTotals,
    foul_free: bool,
    ban_first_moves: bool,
    banned_first_actions: HashSet<usize>,
    first_move_foul_loss: bool,
    board_size: usize,
    square_count: usize,
    actions_per_square: usize,
    action_count: usize,
    engine_board_stride: usize,
    engine_actions_per_square: usize,
    engine_kinds: Vec<usize>,
    engine_to_compact_kind: Vec<Option<usize>>,
    compact_move_directions: usize,
    compact_drop_kind_base: usize,
    output_to_engine_square: Vec<usize>,
    engine_to_output_square: Vec<Option<usize>>,
    writers: Vec<PlaneWriter>,
    // king_candidate・kept_king_candidate_*・last_check_* の writer のどれかを選んだときだけ、着手前後の自駒・利きを取る。
    king_candidate: bool,
    // last_check_* の writer のどれかを選んだときだけ、観測のたびに直近の王手の値を入れ替える。
    last_check: bool,
    // attack_near・attack_far_unknown・premove_attack_near・premove_attack_far_unknown の writer のどれかを
    // 選んだときだけ、観測のたびに飛び利き 1 マス目までの利き数を取る。
    near_attack: bool,
    // premove_attack_* の writer のどれかを選んだときだけ、着手の直前に相手の利き数を取る。
    premove_attack: bool,
    // last_real_attack_diff_* の writer のどれかを選んだときだけ、本手の直前・直後に手番側の利き数を取る。
    last_real_attack: bool,
    assemble_inputs: bool,
    history_frames: usize,
    history_channels: Vec<usize>,
    real_history_frames: usize,
    real_history_channels: Vec<usize>,
    current_channels: Vec<usize>,
    input_channels: usize,
    // apply_batch が step ごとに受け取り、take_records で返す f32 の個数。中身は Python が決め、
    // Rust は解釈しない。
    step_payload_width: usize,
    // 局ごとの開始状態。None なら全局 initial_sfen の初期局面から始める。
    initial_states: Option<Vec<InitialState>>,
}

impl DriverConfig {
    fn color_index(color: Color) -> usize {
        if color == Color::Black { 0 } else { 1 }
    }

    fn uses_foul_mask2(&self, game_index: usize, color: Color) -> bool {
        self.foul_mask2
            .get(game_index)
            .is_some_and(|sides| sides[Self::color_index(color)])
    }

    fn output_square(&self, square: Square, color: Color) -> Option<usize> {
        let engine_square =
            (square.file() as usize - 1) * self.engine_board_stride + square.rank() as usize - 1;
        let absolute = *self.engine_to_output_square.get(engine_square)?.as_ref()?;
        Some(if color == Color::White {
            self.square_count - 1 - absolute
        } else {
            absolute
        })
    }

    fn engine_action_to_policy(&self, engine_action: usize, color: Color) -> Option<usize> {
        let engine_square = engine_action / self.engine_actions_per_square;
        let engine_kind = engine_action % self.engine_actions_per_square;
        let mut output_square = *self.engine_to_output_square.get(engine_square)?.as_ref()?;
        if color == Color::White {
            output_square = self.square_count - 1 - output_square;
        }
        let compact_kind = *self.engine_to_compact_kind.get(engine_kind)?.as_ref()?;
        Some(output_square * self.actions_per_square + compact_kind)
    }

    fn policy_action_to_engine(&self, policy_action: usize, color: Color) -> Option<usize> {
        if policy_action >= self.action_count {
            return None;
        }
        let mut output_square = policy_action / self.actions_per_square;
        if color == Color::White {
            output_square = self.square_count - 1 - output_square;
        }
        let compact_kind = policy_action % self.actions_per_square;
        let engine_square = *self.output_to_engine_square.get(output_square)?;
        let engine_kind = *self.engine_kinds.get(compact_kind)?;
        Some(engine_square * self.engine_actions_per_square + engine_kind)
    }

    fn same_foul_class(&self, action: usize) -> Vec<usize> {
        let square = action / self.actions_per_square;
        let kind = action % self.actions_per_square;
        if kind >= self.compact_drop_kind_base {
            return (self.compact_drop_kind_base..self.actions_per_square)
                .map(|candidate| square * self.actions_per_square + candidate)
                .collect();
        }
        let base = kind % self.compact_move_directions;
        [base, base + self.compact_move_directions]
            .into_iter()
            .filter(|candidate| *candidate < self.compact_drop_kind_base)
            .map(|candidate| square * self.actions_per_square + candidate)
            .collect()
    }
}

#[derive(Clone, Default)]
struct SideState {
    self_last_check: bool,
    // 進行中のターンで反則があったか。本手でターンを閉じるときに last_turn_fouled へ移す。
    turn_fouled: bool,
    // 直前に完了したこのプレイヤーのターンに反則があったか。相手がこれを観測する。
    last_turn_fouled: bool,
    last_real_move: Option<Move>,
    last_real_kind: Option<PieceKind>,
    last_real_promoted: bool,
    my_capture_kind: Option<PieceKind>,
    // 直前の本手の行き先 (取った駒の面が位置に使う)。本手のたびに last_real_move と一緒に入れる。
    // 途中局面から始めるとき、相手の直前の本手は見えないが、駒を取ったマスは見えるので、
    // last_real_move とは別に持つ。
    my_capture_to: Option<Square>,
    // このプレイヤーの王手の本手で作った相手玉の推定位置 (出力 square 順)。次の
    // このプレイヤーの着手 (反則を含む) で作り直すか消す。
    king_candidate: Option<Vec<f32>>,
    // king_candidate と同じ値。反則の指し直しでは消さず、次のこのプレイヤーの本手で作り直すか消す。
    kept_king_candidate: Option<Vec<f32>>,
    // 直近の王手の値: このプレイヤーの王手の本手の後の手番の観測 (kept_king_candidate がある観測) での、
    // KingCandidate と同じ値 (取られたマスの補正を含む) と、自駒の近い利きのあるマスを 1.0 にした面
    // (出力 square 順)。その観測のたびに入れ替え、ほかの観測・着手では変えない。
    last_check_king_candidate: Option<Vec<f32>>,
    last_check_attack_near: Option<Vec<f32>>,
    // このプレイヤーの自駒の利き数 (全部と、飛び利き 1 マス目まで。SFEN 順) を、相手の直前の本手の
    // 直前の盤面で取ったもの (env の _premove_reach)。相手の本手のたびに入れ替える。None なら
    // 現局面の値を使う。
    premove_attack: Option<(Vec<u8>, Vec<u8>)>,
    // このプレイヤーの直前の本手の直前と直後の、自駒の利き数 (SFEN 順。env の
    // _last_real_attack_counts_before・_after)。このプレイヤーの本手のたびに入れ替える。None なら
    // 両方とも現局面の値を使う。
    last_real_attack: Option<(Vec<u8>, Vec<u8>)>,
}

// 途中局面から始める局の、Python から受け取る状態 (initial_states の 1 要素)。マスは絶対座標の
// (筋, 段)、駒種は CSA の文字列。
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PySideToMoveStart {
    self_last_check: bool,
    turn_fouled: bool,
    last_turn_fouled: bool,
    // (移動元の筋, 段, 行き先の筋, 段)。駒打ちは移動元が (0, 0)。
    last_real_move: Option<(u8, u8, u8, u8)>,
    last_real_kind: Option<String>,
    last_real_promoted: bool,
    my_capture_kind: Option<String>,
    my_capture_to: Option<(u8, u8)>,
    king_candidate: Option<Vec<f32>>,
    // キーが無ければ None (この状態を渡さない呼び出し側のため)。
    #[pyo3(default)]
    kept_king_candidate: Option<Vec<f32>>,
    // キーが無ければ None (この状態を渡さない呼び出し側のため)。
    #[pyo3(default)]
    last_check_king_candidate: Option<Vec<f32>>,
    #[pyo3(default)]
    last_check_attack_near: Option<Vec<f32>>,
    // SideState::premove_attack (自駒の利き数の全部と飛び利き 1 マス目まで) を、出力 square 順で。
    // キーが無いか None なら、相手の本手が来るまで現局面の値を使う (従来どおり)。
    #[pyo3(default)]
    premove_attack: Option<(Vec<u8>, Vec<u8>)>,
    // SideState::last_real_attack (直前の本手の直前と直後の自駒の利き数) を、出力 square 順で。
    // キーが無いか None なら、このプレイヤーの次の本手まで現局面の値を使う。
    #[pyo3(default)]
    last_real_attack: Option<(Vec<u8>, Vec<u8>)>,
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyOpponentStart {
    self_last_check: bool,
    last_turn_fouled: bool,
    my_capture_kind: Option<String>,
    my_capture_to: Option<(u8, u8)>,
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyInitialState {
    sfen: String,
    fouls: (i8, i8),
    last_info: Option<u8>,
    // エンジンの直前の手 (手番側自身の反則の手のときだけ。CSA)。
    last_move: Option<String>,
    foul_excluded: Vec<usize>,
    // 手番側のこのターンの反則の手 (CSA、古い順)。マスク 2 の入力。キーが無ければ空。
    #[pyo3(default)]
    turn_fouls: Vec<String>,
    side_to_move: PySideToMoveStart,
    opponent: PyOpponentStart,
    // 共有の直前の駒取り (駒種, 盤上の駒種, マス)。
    last_capture: Option<(String, String, (u8, u8))>,
}

#[derive(Clone)]
struct InitialState {
    game: GameApi,
    side: [SideState; 2],
    last_capture: Option<(PieceKind, PieceKind, Square)>,
    foul_excluded: Vec<bool>,
    turn_fouls: Vec<Move>,
}

fn start_square((file, rank): (u8, u8)) -> Result<Square, String> {
    Square::new(file, rank).ok_or_else(|| format!("invalid square ({file}, {rank})"))
}

fn start_kind(kind: &str) -> Result<PieceKind, String> {
    csa_to_piece_kind(kind).map_err(|_| format!("invalid piece kind {kind:?}"))
}

fn start_optional_kind(kind: Option<&String>) -> Result<Option<PieceKind>, String> {
    kind.map(|kind| start_kind(kind)).transpose()
}

// 出力 square 順の利き数を、GameApi::attack_counts の並び (SFEN 順。GameSlot::attack_value が読む
// 添字) へ並べ直す。
fn attack_counts_from_output_order(values: &[u8], color: Color, config: &DriverConfig) -> Vec<u8> {
    let mut counts = vec![0u8; config.board_size * config.board_size];
    for square in Square::all() {
        if let Some(index) = config.output_square(square, color) {
            let row = square.rank() as usize - 1;
            let column = config.board_size - square.file() as usize;
            counts[row * config.board_size + column] = values[index];
        }
    }
    counts
}

impl InitialState {
    fn parse(state: PyInitialState, config: &DriverConfig) -> Result<Self, String> {
        let mut game = GameApi::new(
            &state.sfen,
            config.game_kind,
            !config.foul_free,
            config.promotion_rank,
            state.fouls.0,
            state.fouls.1,
            config.draw_move_count,
            state.last_info,
        )
        .map_err(|error| error.to_string())?;
        if let Some(csa) = &state.last_move {
            let mv = csa_to_move(csa, game.position())
                .map_err(|_| format!("invalid last_move {csa:?}"))?;
            game.set_last_move(Some(mv));
        }
        let color = game.position().side_to_move();
        let mover = &state.side_to_move;
        let last_real_kind = start_optional_kind(mover.last_real_kind.as_ref())?;
        let last_real_move = match mover.last_real_move {
            None => None,
            Some((0, 0, to_file, to_rank)) => Some(Move::Drop {
                piece: Piece::new(
                    last_real_kind.ok_or("a dropped last_real_move needs last_real_kind")?,
                    color,
                ),
                to: start_square((to_file, to_rank))?,
            }),
            Some((from_file, from_rank, to_file, to_rank)) => Some(Move::Normal {
                from: start_square((from_file, from_rank))?,
                to: start_square((to_file, to_rank))?,
                promote: mover.last_real_promoted,
            }),
        };
        if let Some(king) = &mover.king_candidate
            && king.len() != config.square_count
        {
            return Err("king_candidate must have one value per square".to_string());
        }
        if let Some(king) = &mover.kept_king_candidate
            && king.len() != config.square_count
        {
            return Err("kept_king_candidate must have one value per square".to_string());
        }
        if let Some(king) = &mover.last_check_king_candidate
            && king.len() != config.square_count
        {
            return Err("last_check_king_candidate must have one value per square".to_string());
        }
        if let Some(near) = &mover.last_check_attack_near
            && near.len() != config.square_count
        {
            return Err("last_check_attack_near must have one value per square".to_string());
        }
        let premove_attack = match &mover.premove_attack {
            None => None,
            Some((all, near)) => {
                if all.len() != config.square_count || near.len() != config.square_count {
                    return Err("premove_attack must have one value per square".to_string());
                }
                Some((
                    attack_counts_from_output_order(all, color, config),
                    attack_counts_from_output_order(near, color, config),
                ))
            }
        };
        let last_real_attack = match &mover.last_real_attack {
            None => None,
            Some((before, after)) => {
                if before.len() != config.square_count || after.len() != config.square_count {
                    return Err("last_real_attack must have one value per square".to_string());
                }
                Some((
                    attack_counts_from_output_order(before, color, config),
                    attack_counts_from_output_order(after, color, config),
                ))
            }
        };
        let side_to_move = SideState {
            self_last_check: mover.self_last_check,
            turn_fouled: mover.turn_fouled,
            last_turn_fouled: mover.last_turn_fouled,
            last_real_move,
            last_real_kind,
            last_real_promoted: mover.last_real_promoted,
            my_capture_kind: start_optional_kind(mover.my_capture_kind.as_ref())?,
            my_capture_to: mover.my_capture_to.map(start_square).transpose()?,
            king_candidate: mover.king_candidate.clone(),
            kept_king_candidate: mover.kept_king_candidate.clone(),
            last_check_king_candidate: mover.last_check_king_candidate.clone(),
            last_check_attack_near: mover.last_check_attack_near.clone(),
            premove_attack,
            last_real_attack,
        };
        let opponent = SideState {
            self_last_check: state.opponent.self_last_check,
            last_turn_fouled: state.opponent.last_turn_fouled,
            my_capture_kind: start_optional_kind(state.opponent.my_capture_kind.as_ref())?,
            my_capture_to: state.opponent.my_capture_to.map(start_square).transpose()?,
            ..SideState::default()
        };
        let mut side = [SideState::default(), SideState::default()];
        side[DriverConfig::color_index(color)] = side_to_move;
        side[DriverConfig::color_index(color.flip())] = opponent;
        let last_capture = match &state.last_capture {
            None => None,
            Some((kind, board_kind, square)) => Some((
                start_kind(kind)?,
                start_kind(board_kind)?,
                start_square(*square)?,
            )),
        };
        let mut foul_excluded = vec![false; config.action_count];
        for action in &state.foul_excluded {
            *foul_excluded
                .get_mut(*action)
                .ok_or_else(|| format!("foul_excluded action {action} is out of range"))? = true;
        }
        let turn_fouls = state
            .turn_fouls
            .iter()
            .map(|csa| {
                csa_to_move(csa, game.position())
                    .map_err(|_| format!("invalid turn_fouls move {csa:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            game,
            side,
            last_capture,
            foul_excluded,
            turn_fouls,
        })
    }
}

// 手番側から見た自駒と、自駒の利き (近・遠)。出力 square 順。
struct OwnView {
    kinds: Vec<Option<PieceKind>>,
    near: Vec<f32>,
    far: Vec<f32>,
}

// attacks.reach_from_game の _NEAR_SCALE / _FAR_SCALE (np.float32)。
const REACH_NEAR_SCALE: f32 = (1.0_f64 / 6.0) as f32;
const REACH_FAR_SCALE: f32 = (1.0_f64 / 4.0) as f32;
// observation.compute_reach の _REACH_FAR_STEP。
const REACH_FAR_STEP: f32 = 1.0 / 4.0;

const DIAG4: [(isize, isize); 4] = [(1, -1), (-1, -1), (1, 1), (-1, 1)];
const ORTHO4: [(isize, isize); 4] = [(0, -1), (0, 1), (1, 0), (-1, 0)];
// observation.apply_capture_king_heuristic_planes の周囲 8 マス。
const NEIGHBORS8: [(isize, isize); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

// observation._REACH_SPEC の slide 方向 (手番側視点、前 = rank 減)。
fn slide_directions(kind: PieceKind) -> &'static [(isize, isize)] {
    match kind {
        PieceKind::Lance => &[(0, -1)],
        PieceKind::Bishop | PieceKind::ProBishop => &DIAG4,
        PieceKind::Rook | PieceKind::ProRook => &ORTHO4,
        _ => &[],
    }
}

// 出力 square (file index * board_size + rank index) を 1 つ動かした先。盤外は None。
fn step_square(index: usize, delta: (isize, isize), board_size: usize) -> Option<usize> {
    let size = board_size as isize;
    let file = (index / board_size) as isize + delta.0;
    let rank = (index % board_size) as isize + delta.1;
    if (0..size).contains(&file) && (0..size).contains(&rank) {
        Some(file as usize * board_size + rank as usize)
    } else {
        None
    }
}

// observation.compute_reach の遠い側 (slide の 2 マス目以降)。遮るのは pieces の駒だけ。
// king_candidate_at_check_from_context は近い側を使わないので作らない。
fn moved_far_reach(pieces: &[(usize, PieceKind)], board_size: usize) -> Vec<f32> {
    let mut far = vec![0.0_f32; board_size * board_size];
    for (origin, kind) in pieces.iter().copied() {
        for delta in slide_directions(kind).iter().copied() {
            let mut square = step_square(origin, delta, board_size);
            let mut step = 1;
            while let Some(index) = square {
                if step >= 2 {
                    far[index] += REACH_FAR_STEP;
                }
                if pieces.iter().any(|(occupied, _)| *occupied == index) {
                    break;
                }
                square = step_square(index, delta, board_size);
                step += 1;
            }
        }
    }
    for value in &mut far {
        *value = value.clamp(0.0, 1.0);
    }
    far
}

// observation.king_candidate_at_check_from_context。
fn king_candidate_at_check(before: &OwnView, after: &OwnView, board_size: usize) -> Vec<f32> {
    let square_count = board_size * board_size;
    let mut far_increase: Vec<bool> = (0..square_count)
        .map(|index| after.far[index] > before.far[index])
        .collect();
    let moved = |from: &OwnView, to: &OwnView| -> Vec<(usize, PieceKind)> {
        (0..square_count)
            .filter_map(|index| {
                from.kinds[index]
                    .filter(|kind| to.kinds[index] != Some(*kind))
                    .map(|kind| (index, kind))
            })
            .collect()
    };
    let moved_from = moved(before, after);
    let moved_to = moved(after, before);
    if !moved_from.is_empty() || !moved_to.is_empty() {
        let reach_from = moved_far_reach(&moved_from, board_size);
        let reach_to = moved_far_reach(&moved_to, board_size);
        for index in 0..square_count {
            far_increase[index] |= reach_to[index] > 0.0;
            far_increase[index] |= (after.far[index] - reach_to[index]).max(0.0)
                > (before.far[index] - reach_from[index]).max(0.0);
        }
    }
    (0..square_count)
        .map(|index| {
            if before.near[index] > 0.0
                || before.kinds[index].is_some()
                || after.kinds[index].is_some()
            {
                0.0
            } else if after.near[index] > 0.0 {
                1.0
            } else if far_increase[index] {
                0.5
            } else {
                0.0
            }
        })
        .collect()
}

#[derive(Default)]
struct GameBuffers {
    frame_bits: Vec<u16>,
    masks: Vec<u8>,
    actions: Vec<i16>,
    players: Vec<u8>,
    fouls_own: Vec<i16>,
    fouls_opp: Vec<i16>,
    plies: Vec<u16>,
    move_counts: Vec<u16>,
    infos: Vec<u8>,
    behavior_probs: Vec<f32>,
    step_payload: Vec<f32>,
    opponent_board: Vec<u8>,
}

impl GameBuffers {
    fn steps(&self) -> usize {
        self.actions.len()
    }
}

struct PendingStep {
    color: Color,
    frame_bits: Vec<u16>,
    mask: Vec<u8>,
    fouls_own: i16,
    fouls_opp: i16,
    ply: u16,
    move_count: u16,
    first_move: bool,
    opponent_board: Vec<u8>,
}

struct GameSlot {
    game_index: usize,
    game: GameApi,
    side: [SideState; 2],
    history: [VecDeque<Vec<f32>>; 2],
    real_history: [VecDeque<Vec<f32>>; 2],
    real_last_move_count: [Option<u16>; 2],
    last_capture_kind: Option<PieceKind>,
    last_capture_board_kind: Option<PieceKind>,
    last_capture_to: Option<Square>,
    foul_excluded: Vec<bool>,
    // 手番側のこのターンの反則の手 (本手で空にする)。マスク 2 の入力。
    turn_fouls: Vec<Move>,
    ply: u16,
    pending: Option<PendingStep>,
    buffers: GameBuffers,
    result_black: Option<i8>,
}

struct ObservationRow {
    slot_index: usize,
    frame: Vec<f32>,
    mask: Vec<u8>,
    color: u8,
    move_count: u16,
    ply: u16,
    first_move: u8,
    input: Vec<f32>,
}

impl GameSlot {
    fn new(game_index: usize, config: &DriverConfig) -> Result<Self, String> {
        if let Some(states) = &config.initial_states {
            let state = states
                .get(game_index)
                .ok_or_else(|| format!("no initial state for game {game_index}"))?;
            let (last_capture_kind, last_capture_board_kind, last_capture_to) = match state
                .last_capture
            {
                Some((kind, board_kind, square)) => (Some(kind), Some(board_kind), Some(square)),
                None => (None, None, None),
            };
            return Ok(Self {
                game_index,
                game: state.game.clone(),
                side: state.side.clone(),
                history: std::array::from_fn(|_| VecDeque::new()),
                real_history: std::array::from_fn(|_| VecDeque::new()),
                real_last_move_count: [None, None],
                last_capture_kind,
                last_capture_board_kind,
                last_capture_to,
                foul_excluded: state.foul_excluded.clone(),
                turn_fouls: state.turn_fouls.clone(),
                ply: 0,
                pending: None,
                buffers: GameBuffers::default(),
                result_black: None,
            });
        }
        let game = GameApi::new(
            &config.initial_sfen,
            config.game_kind,
            !config.foul_free,
            config.promotion_rank,
            config.initial_fouls,
            config.initial_fouls,
            config.draw_move_count,
            None,
        )
        .map_err(|error| error.to_string())?;
        Ok(Self {
            game_index,
            game,
            side: [SideState::default(), SideState::default()],
            history: std::array::from_fn(|_| VecDeque::new()),
            real_history: std::array::from_fn(|_| VecDeque::new()),
            real_last_move_count: [None, None],
            last_capture_kind: None,
            last_capture_board_kind: None,
            last_capture_to: None,
            foul_excluded: vec![false; config.action_count],
            turn_fouls: Vec::new(),
            ply: 0,
            pending: None,
            buffers: GameBuffers::default(),
            result_black: None,
        })
    }

    fn view_setting(&self, config: &DriverConfig) -> Setting {
        let mut setting = self.game.setting().clone();
        if config.foul_free {
            setting.is_tsuitate = true;
        }
        setting
    }

    fn move_count(&self) -> u16 {
        self.game.position().ply().saturating_sub(1)
    }

    fn write_square(
        frame: &mut [f32],
        channel: usize,
        square: Square,
        color: Color,
        config: &DriverConfig,
        value: f32,
    ) {
        if let Some(output_square) = config.output_square(square, color) {
            frame[channel * config.square_count + output_square] = value;
        }
    }

    fn fill_channel(frame: &mut [f32], channel: usize, config: &DriverConfig, value: f32) {
        let start = channel * config.square_count;
        frame[start..start + config.square_count].fill(value);
    }

    fn attack_value(raw: &[u8], square: Square, config: &DriverConfig) -> u8 {
        let row = square.rank() as usize - 1;
        let column = config.board_size - square.file() as usize;
        raw[row * config.board_size + column]
    }

    // observation._write_attack_near_far_binary_planes: attacks.reach_from_game の近 (飛び利き 1 マス目
    // までの利き数) が 0 より大きいマスか (近)、遠 (全部 - 近) が 0 より大きく近が 0 のマスか (不明) に 1.0。
    fn write_near_far(
        frame: &mut [f32],
        channel: usize,
        all: &[u8],
        near: &[u8],
        unknown: bool,
        color: Color,
        config: &DriverConfig,
    ) {
        for square in Square::all() {
            if config.output_square(square, color).is_none() {
                continue;
            }
            let near_count = Self::attack_value(near, square, config);
            let all_count = Self::attack_value(all, square, config);
            let on = if unknown {
                near_count == 0 && all_count > near_count
            } else {
                near_count > 0
            };
            if on {
                Self::write_square(frame, channel, square, color, config, 1.0);
            }
        }
    }

    // observation._write_premove_attack_diff_planes・_write_last_real_attack_diff_planes: 利き数が
    // from で 0、to で 0 より大きいマスに 1.0。
    fn write_attack_gained(
        frame: &mut [f32],
        channel: usize,
        from: &[u8],
        to: &[u8],
        color: Color,
        config: &DriverConfig,
    ) {
        for square in Square::all() {
            if config.output_square(square, color).is_none() {
                continue;
            }
            if Self::attack_value(from, square, config) == 0
                && Self::attack_value(to, square, config) > 0
            {
                Self::write_square(frame, channel, square, color, config, 1.0);
            }
        }
    }

    // attacks.reach_from_game と env._own_board を、king_candidate が使う形で取る。
    fn own_view(&self, color: Color, config: &DriverConfig) -> OwnView {
        let all_counts = self.game.attack_counts(color, true, None);
        let near_counts = self.game.attack_counts(color, true, Some(1));
        let mut view = OwnView {
            kinds: vec![None; config.square_count],
            near: vec![0.0; config.square_count],
            far: vec![0.0; config.square_count],
        };
        for square in Square::all() {
            let Some(index) = config.output_square(square, color) else {
                continue;
            };
            let near = Self::attack_value(&near_counts, square, config);
            let all = Self::attack_value(&all_counts, square, config);
            view.near[index] = (near as f32 * REACH_NEAR_SCALE).clamp(0.0, 1.0);
            view.far[index] = ((all as i16 - near as i16) as f32 * REACH_FAR_SCALE).clamp(0.0, 1.0);
            view.kinds[index] = self
                .game
                .position()
                .piece_at(square)
                .filter(|piece| piece.color() == color)
                .map(|piece| piece.piece_kind());
        }
        view
    }

    // 手番側から見た相手駒の配置 (出力 square 順)。0 は相手駒なし、それ以外は
    // ATTACK_COUNT_PIECE_KINDS の index + 1。belief の学習目標に使う。
    fn opponent_board(&self, color: Color, config: &DriverConfig) -> Vec<u8> {
        let mut board = vec![0u8; config.square_count];
        for square in Square::all() {
            let Some(index) = config.output_square(square, color) else {
                continue;
            };
            let Some(piece) = self
                .game
                .position()
                .piece_at(square)
                .filter(|piece| piece.color() != color)
            else {
                continue;
            };
            let kind_index = ATTACK_COUNT_PIECE_KINDS
                .iter()
                .position(|candidate| *candidate == piece.piece_kind())
                .expect("every piece kind has an attack plane");
            board[index] = (kind_index + 1) as u8;
        }
        board
    }

    // observation.apply_capture_king_heuristic_planes: 王手した駒を玉が取ったなら、
    // 取られたマスに玉がいる。
    fn king_candidate_with_capture(
        &self,
        king: &[f32],
        color: Color,
        config: &DriverConfig,
    ) -> Vec<f32> {
        let mut king = king.to_vec();
        if self.last_capture_kind.is_none() {
            return king;
        }
        let Some(square) = self.last_capture_to else {
            return king;
        };
        let Some(index) = config.output_square(square, color) else {
            return king;
        };
        let near_counts = self.game.attack_counts(color, true, Some(1));
        let occupied = self
            .game
            .position()
            .piece_at(square)
            .is_some_and(|piece| piece.color() == color);
        if Self::attack_value(&near_counts, square, config) > 0 || occupied {
            return king;
        }
        if NEIGHBORS8.iter().any(|delta| {
            step_square(index, *delta, config.board_size).is_some_and(|near| king[near] > 0.0)
        }) {
            king[index] = 1.0;
        }
        king
    }

    fn encode_frame(&self, color: Color, config: &DriverConfig) -> Vec<f32> {
        let mut frame = vec![0.0; config.writers.len() * config.square_count];
        let color_index = DriverConfig::color_index(color);
        let side = &self.side[color_index];
        let opponent_side = &self.side[1 - color_index];
        let info = self.game.last_info();
        let attack_counts = self.game.attack_counts(color, true, None);
        let piece_attack_counts = self.game.attack_counts_by_piece_kind(color, true, None);
        let near_attack_counts = config
            .near_attack
            .then(|| self.game.attack_counts(color, true, Some(1)));
        let fouls = self.game.fouls();
        let own_remaining = if color == Color::Black {
            fouls[0]
        } else {
            fouls[1]
        };
        let opponent_remaining = if color == Color::Black {
            fouls[1]
        } else {
            fouls[0]
        };
        let self_foul_count = (config.initial_fouls as i16 - own_remaining as i16).max(0) as u8;
        let opponent_foul_count =
            (config.initial_fouls as i16 - opponent_remaining as i16).max(0) as u8;
        let last_move = self.game.last_move();
        let my_last_move =
            last_move.filter(|mv| crate::rl::infer_last_move_color(&self.game, mv) == color);

        for (channel, writer) in config.writers.iter().copied().enumerate() {
            match writer {
                PlaneWriter::Board(kind) => {
                    let mut pieces = self.game.position().piece_bitboard(Piece::new(kind, color));
                    while let Some(square) = pieces.pop() {
                        Self::write_square(&mut frame, channel, square, color, config, 1.0);
                    }
                }
                PlaneWriter::InfoCheck => {
                    if matches!(info, Some(Info::Check | Info::FoulUnderCheck)) {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::SelfLastCheck => {
                    if side.self_last_check {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::PiecePosition => {
                    let mut pieces = self.game.position().player_bitboard(color);
                    while let Some(square) = pieces.pop() {
                        let value = if self
                            .game
                            .position()
                            .piece_at(square)
                            .is_some_and(|piece| piece.piece_kind() == PieceKind::King)
                        {
                            2.0
                        } else {
                            1.0
                        };
                        Self::write_square(&mut frame, channel, square, color, config, value);
                    }
                }
                PlaneWriter::MoveProgress => {
                    let progress = self.move_count() as f32 / config.draw_move_count.max(1) as f32;
                    Self::fill_channel(&mut frame, channel, config, progress.clamp(0.0, 1.0));
                }
                PlaneWriter::Attack(kind) => {
                    let kind_index = ATTACK_COUNT_PIECE_KINDS
                        .iter()
                        .position(|candidate| *candidate == kind)
                        .expect("validated piece kind must have an attack plane");
                    let plane_size = config.square_count;
                    let raw = &piece_attack_counts
                        [kind_index * plane_size..(kind_index + 1) * plane_size];
                    for square in Square::all() {
                        if config.output_square(square, color).is_some()
                            && Self::attack_value(raw, square, config) > 0
                        {
                            Self::write_square(&mut frame, channel, square, color, config, 1.0);
                        }
                    }
                }
                PlaneWriter::AttackAtLeast(threshold) => {
                    for square in Square::all() {
                        if config.output_square(square, color).is_some()
                            && Self::attack_value(&attack_counts, square, config) >= threshold
                        {
                            Self::write_square(&mut frame, channel, square, color, config, 1.0);
                        }
                    }
                }
                PlaneWriter::HandAtLeast(kind, threshold) => {
                    let held = self
                        .game
                        .position()
                        .hand(Piece::new(kind, color))
                        .unwrap_or(0);
                    if held >= threshold {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::OpponentFoulAtLeast(threshold) => {
                    if opponent_foul_count >= threshold {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::SelfFoulAtLeast(threshold) => {
                    if self_foul_count >= threshold {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::OpponentLastTurnFoul => {
                    if opponent_side.last_turn_fouled {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::LastRealTo(kind) => {
                    if side.last_real_kind == Some(kind)
                        && let Some(mv) = side.last_real_move
                    {
                        Self::write_square(&mut frame, channel, move_to(mv), color, config, 1.0);
                    }
                }
                PlaneWriter::Capture(kind) => {
                    if self.last_capture_kind == Some(kind)
                        && let Some(square) = self.last_capture_to
                    {
                        Self::write_square(&mut frame, channel, square, color, config, 1.0);
                    }
                }
                PlaneWriter::LastFoulFrom => {
                    if let Some(Move::Normal { from, .. }) = my_last_move {
                        Self::write_square(&mut frame, channel, from, color, config, 1.0);
                    }
                }
                PlaneWriter::LastFoulTo => {
                    if let Some(Move::Normal { to, .. }) = my_last_move {
                        Self::write_square(&mut frame, channel, to, color, config, 1.0);
                    }
                }
                PlaneWriter::LastFoulDrop => {
                    if let Some(Move::Drop { to, .. }) = my_last_move {
                        Self::write_square(&mut frame, channel, to, color, config, 1.0);
                    }
                }
                PlaneWriter::PlayerColor => {
                    if color == Color::Black {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::LastRealFrom => {
                    if let Some(Move::Normal { from, .. }) = side.last_real_move {
                        Self::write_square(&mut frame, channel, from, color, config, 1.0);
                    }
                }
                PlaneWriter::MyCapture(kind) => {
                    if side.my_capture_kind == Some(kind)
                        && let Some(square) = side.my_capture_to
                    {
                        Self::write_square(&mut frame, channel, square, color, config, 1.0);
                    }
                }
                PlaneWriter::LastRealToPromoted(kind) => {
                    if side.last_real_kind == Some(kind)
                        && let Some(mv) = side.last_real_move
                    {
                        let value = if side.last_real_promoted { 2.0 } else { 1.0 };
                        Self::write_square(&mut frame, channel, move_to(mv), color, config, value);
                    }
                }
                PlaneWriter::LastFoulMove => match my_last_move {
                    Some(Move::Normal { from, to, .. }) => {
                        Self::write_square(&mut frame, channel, from, color, config, -1.0);
                        Self::write_square(&mut frame, channel, to, color, config, 1.0);
                    }
                    Some(Move::Drop { to, .. }) => {
                        Self::write_square(&mut frame, channel, to, color, config, 2.0);
                    }
                    None => {}
                },
                PlaneWriter::CaptureKinded(order) => {
                    if let Some(kind) = self.last_capture_kind
                        && let Some(index) = order.position(kind)
                        && let Some(square) = self.last_capture_to
                    {
                        let value = order.ratio(index) as f32;
                        Self::write_square(&mut frame, channel, square, color, config, value);
                    }
                }
                PlaneWriter::LastRealMoveWithPromotion(piece_order, drop_order) => {
                    match side.last_real_move {
                        Some(Move::Normal { from, to, .. }) => {
                            let from_value = if side.last_real_promoted { -0.5 } else { -1.0 };
                            let to_value = side
                                .last_real_kind
                                .and_then(|kind| piece_order.position(kind))
                                .map_or(1.0, |index| piece_order.ratio(index) as f32);
                            Self::write_square(
                                &mut frame, channel, from, color, config, from_value,
                            );
                            Self::write_square(&mut frame, channel, to, color, config, to_value);
                        }
                        Some(Move::Drop { to, .. }) => {
                            let value = side
                                .last_real_kind
                                .and_then(|kind| drop_order.position(kind))
                                .map_or(2.0, |index| (2.0 + drop_order.ratio(index)) as f32);
                            Self::write_square(&mut frame, channel, to, color, config, value);
                        }
                        None => {}
                    }
                }
                PlaneWriter::MyCaptureKinded(order) => {
                    if let Some(kind) = side.my_capture_kind
                        && let Some(index) = order.position(kind)
                        && let Some(square) = side.my_capture_to
                    {
                        let value = order.ratio(index) as f32;
                        Self::write_square(&mut frame, channel, square, color, config, value);
                    }
                }
                PlaneWriter::KingCandidate => {
                    if let Some(king) = &side.king_candidate {
                        let king = self.king_candidate_with_capture(king, color, config);
                        let start = channel * config.square_count;
                        frame[start..start + config.square_count].copy_from_slice(&king);
                    }
                }
                PlaneWriter::LastFoulMoveNoDrop => {
                    if let Some(Move::Normal { from, to, .. }) = my_last_move {
                        Self::write_square(&mut frame, channel, from, color, config, -1.0);
                        Self::write_square(&mut frame, channel, to, color, config, 1.0);
                    }
                }
                PlaneWriter::KeptKingCandidateCertain | PlaneWriter::KeptKingCandidateWithFar => {
                    if let Some(king) = &side.kept_king_candidate {
                        // KingCandidate と同じ値 (取られたマスの補正を含む) を、確定 (1.0) だけか、
                        // 0 より大きいマス全部 (1.0 と 0.5) かで 1.0 にする。
                        let king = self.king_candidate_with_capture(king, color, config);
                        let certain_only = matches!(writer, PlaneWriter::KeptKingCandidateCertain);
                        let start = channel * config.square_count;
                        for (index, value) in king.iter().enumerate() {
                            if (certain_only && *value == 1.0) || (!certain_only && *value > 0.0) {
                                frame[start + index] = 1.0;
                            }
                        }
                    }
                }
                PlaneWriter::KeptKingCandidateFarOnly => {
                    if let Some(king) = &side.kept_king_candidate {
                        // KeptKingCandidateCertain・KeptKingCandidateWithFar と同じ値のうち、0.5 のマス
                        // (遠い利きだけが増えたマス) を 1.0 にする。
                        let king = self.king_candidate_with_capture(king, color, config);
                        let start = channel * config.square_count;
                        for (index, value) in king.iter().enumerate() {
                            if *value == 0.5 {
                                frame[start + index] = 1.0;
                            }
                        }
                    }
                }
                PlaneWriter::LastRealMoveNoDrop => {
                    if let Some(Move::Normal { from, to, .. }) = side.last_real_move {
                        Self::write_square(&mut frame, channel, from, color, config, -1.0);
                        Self::write_square(&mut frame, channel, to, color, config, 1.0);
                    }
                }
                PlaneWriter::LastRealPromoted => {
                    // 自分の直前の本手が成る操作なら全面 1.0 (LastRealToPromoted の 2.0 と同じ判定)。
                    if side.last_real_promoted {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::OpponentPieceAtLeast(kind, threshold, total) => {
                    // 相手の盤上 + 持駒の数 = 両者の合計 - 自分の盤上の駒 (成駒を含む) - 自分の持駒。
                    // 相手の駒は読まない。
                    let position = self.game.position();
                    let on_board = position.piece_bitboard(Piece::new(kind, color)).count()
                        + kind.promote().map_or(0, |promoted| {
                            position.piece_bitboard(Piece::new(promoted, color)).count()
                        });
                    let in_hand = position.hand(Piece::new(kind, color)).unwrap_or(0);
                    let remaining = i16::from(total) - i16::from(on_board) - i16::from(in_hand);
                    if remaining >= i16::from(threshold) {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::LastRealDrop => {
                    if let Some(Move::Drop { to, .. }) = side.last_real_move {
                        Self::write_square(&mut frame, channel, to, color, config, 1.0);
                    }
                }
                PlaneWriter::CapturePosition => {
                    // 駒種を問わず、取られたマスに 1.0。
                    if let Some(square) = self.last_capture_to {
                        Self::write_square(&mut frame, channel, square, color, config, 1.0);
                    }
                }
                PlaneWriter::MyCaptureKind(kind) => {
                    // 自分の直前の本手で取った駒の駒種なら全面 1.0 (位置は書かない)。
                    if side.my_capture_kind == Some(kind) {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::LastCheckKingCandidateCertain
                | PlaneWriter::LastCheckKingCandidateFarOnly => {
                    if let Some(king) = &side.last_check_king_candidate {
                        // 直近の王手の値 (取られたマスの補正を含む) のうち、確定 (1.0) か
                        // 飛び利きのみ (0.5) のマスを 1.0 にする。
                        let target = if matches!(writer, PlaneWriter::LastCheckKingCandidateCertain)
                        {
                            1.0
                        } else {
                            0.5
                        };
                        let start = channel * config.square_count;
                        for (index, value) in king.iter().enumerate() {
                            if *value == target {
                                frame[start + index] = 1.0;
                            }
                        }
                    }
                }
                PlaneWriter::LastCheckAttackNear => {
                    if let Some(near) = &side.last_check_attack_near {
                        let start = channel * config.square_count;
                        frame[start..start + config.square_count].copy_from_slice(near);
                    }
                }
                PlaneWriter::LastRealMoveByPiece(kind) => {
                    // LastRealTo と同じ面に、移動元を -1.0 で書き足す (駒打ちは移動先だけ)。
                    if side.last_real_kind == Some(kind) {
                        match side.last_real_move {
                            Some(Move::Normal { from, to, .. }) => {
                                Self::write_square(&mut frame, channel, from, color, config, -1.0);
                                Self::write_square(&mut frame, channel, to, color, config, 1.0);
                            }
                            Some(Move::Drop { to, .. }) => {
                                Self::write_square(&mut frame, channel, to, color, config, 1.0);
                            }
                            None => {}
                        }
                    }
                }
                PlaneWriter::LastRealMoveToPromoted(kind) => {
                    // LastRealToPromoted と同じ面と値に、移動元を -1.0 で書き足す。駒打ちで成駒は生じない。
                    if side.last_real_kind == Some(kind)
                        && let Some(Move::Normal { from, to, .. }) = side.last_real_move
                    {
                        let value = if side.last_real_promoted { 2.0 } else { 1.0 };
                        Self::write_square(&mut frame, channel, from, color, config, -1.0);
                        Self::write_square(&mut frame, channel, to, color, config, value);
                    }
                }
                PlaneWriter::PiecePositionNoKing => {
                    // PiecePosition から玉を除き、自駒に 1.0。
                    let mut pieces = self.game.position().player_bitboard(color);
                    while let Some(square) = pieces.pop() {
                        if !self
                            .game
                            .position()
                            .piece_at(square)
                            .is_some_and(|piece| piece.piece_kind() == PieceKind::King)
                        {
                            Self::write_square(&mut frame, channel, square, color, config, 1.0);
                        }
                    }
                }
                PlaneWriter::AttackNear | PlaneWriter::AttackFarUnknown => {
                    let near = near_attack_counts
                        .as_deref()
                        .expect("near attack counts are taken for near/far writers");
                    Self::write_near_far(
                        &mut frame,
                        channel,
                        &attack_counts,
                        near,
                        matches!(writer, PlaneWriter::AttackFarUnknown),
                        color,
                        config,
                    );
                }
                PlaneWriter::PremoveAttackNear | PlaneWriter::PremoveAttackFarUnknown => {
                    // 相手の直前の本手の直前の盤面での値。相手の本手がまだ無ければ現局面の値 (env と同じ)。
                    let (all, near) = match &side.premove_attack {
                        Some((all, near)) => (all.as_slice(), near.as_slice()),
                        None => (
                            attack_counts.as_slice(),
                            near_attack_counts
                                .as_deref()
                                .expect("near attack counts are taken for premove writers"),
                        ),
                    };
                    Self::write_near_far(
                        &mut frame,
                        channel,
                        all,
                        near,
                        matches!(writer, PlaneWriter::PremoveAttackFarUnknown),
                        color,
                        config,
                    );
                }
                PlaneWriter::CaptureKind(kind) => {
                    // 相手の直前の本手で取られた駒の駒種なら全面 1.0 (位置は書かない)。Capture と同じく
                    // 取られたマスがあるときだけ。
                    if self.last_capture_kind == Some(kind) && self.last_capture_to.is_some() {
                        Self::fill_channel(&mut frame, channel, config, 1.0);
                    }
                }
                PlaneWriter::PremoveAttackDiffMinus | PlaneWriter::PremoveAttackDiffPlus => {
                    // 相手の直前の本手の直前の盤面での自駒の利き数 (pre) と現局面の利き数 (post) の差。
                    // マイナス = post にだけ利きがあるマス、プラス = pre にだけ利きがあるマス。相手の本手が
                    // まだ無ければ pre は現局面の値 (env と同じ)。
                    let pre = match &side.premove_attack {
                        Some((all, _near)) => all.as_slice(),
                        None => attack_counts.as_slice(),
                    };
                    let (from, to) = if matches!(writer, PlaneWriter::PremoveAttackDiffMinus) {
                        (pre, attack_counts.as_slice())
                    } else {
                        (attack_counts.as_slice(), pre)
                    };
                    Self::write_attack_gained(&mut frame, channel, from, to, color, config);
                }
                PlaneWriter::LastRealAttackDiffPlus | PlaneWriter::LastRealAttackDiffMinus => {
                    // 自分の直前の本手の直前 (before) と直後 (after) の自駒の利き数の差。プラス = after に
                    // だけ利きがあるマス、マイナス = before にだけ利きがあるマス。直前の本手がまだ無ければ
                    // 両方とも現局面の値 (env と同じ)。
                    let (before, after) = match &side.last_real_attack {
                        Some((before, after)) => (before.as_slice(), after.as_slice()),
                        None => (attack_counts.as_slice(), attack_counts.as_slice()),
                    };
                    let (from, to) = if matches!(writer, PlaneWriter::LastRealAttackDiffPlus) {
                        (before, after)
                    } else {
                        (after, before)
                    };
                    Self::write_attack_gained(&mut frame, channel, from, to, color, config);
                }
            }
        }
        frame
    }

    // env.observe の直近の王手の値の入れ替え (observation.last_check_values): 王手の本手の後の手番の観測
    // (kept_king_candidate がある観測) で、KingCandidate と同じ値 (取られたマスの補正を含む) と、自駒の
    // 近い利きのあるマスを 1.0 にした面で入れ替える。
    fn refresh_last_check(&mut self, color: Color, config: &DriverConfig) {
        let color_index = DriverConfig::color_index(color);
        let Some(kept) = &self.side[color_index].kept_king_candidate else {
            return;
        };
        let king = self.king_candidate_with_capture(kept, color, config);
        let near_counts = self.game.attack_counts(color, true, Some(1));
        let mut near = vec![0.0_f32; config.square_count];
        for square in Square::all() {
            if let Some(index) = config.output_square(square, color)
                && Self::attack_value(&near_counts, square, config) > 0
            {
                near[index] = 1.0;
            }
        }
        let side = &mut self.side[color_index];
        side.last_check_king_candidate = Some(king);
        side.last_check_attack_near = Some(near);
    }

    fn legal_mask(&self, color: Color, config: &DriverConfig) -> Vec<u8> {
        let setting = self.view_setting(config);
        let legal = legal_action_indices_for_position(self.game.position(), &setting, None);
        let mut mask = vec![0; config.action_count];
        for engine_action in legal {
            if let Some(action) = config.engine_action_to_policy(engine_action, color) {
                mask[action] = 1;
            }
        }
        if config.ban_first_moves
            && self.side[DriverConfig::color_index(color)]
                .last_real_move
                .is_none()
        {
            for action in &config.banned_first_actions {
                mask[*action] = 0;
            }
        }
        if self.foul_excluded.iter().any(|excluded| *excluded) {
            let mut pruned = mask.clone();
            for (allowed, excluded) in pruned.iter_mut().zip(&self.foul_excluded) {
                if *excluded {
                    *allowed = 0;
                }
            }
            let any = pruned.iter().any(|allowed| *allowed != 0);
            if (config.foul_mask && (any || config.foul_free))
                || (!config.foul_mask && config.foul_free && !any)
            {
                mask = pruned;
            }
        }
        if config.uses_foul_mask2(self.game_index, color) {
            // マスク 2 は従来のマスクと別の除外の集合。除外で候補が尽きたら、マスク 2 を外したマスクに戻す。
            let observation = FoulMask2Observation {
                in_check: matches!(
                    self.game.last_info(),
                    Some(Info::Check) | Some(Info::FoulUnderCheck)
                ),
                last_lost_piece_square: self.last_capture_to,
                turn_fouls: &self.turn_fouls,
                piece_totals: &config.piece_totals,
            };
            let mut pruned = mask.clone();
            for (engine_action, _rules) in
                foul_mask2_actions(self.game.position(), &setting, &observation)
            {
                if let Some(action) = config.engine_action_to_policy(engine_action, color) {
                    pruned[action] = 0;
                }
            }
            if pruned.iter().any(|allowed| *allowed != 0) {
                mask = pruned;
            }
        }
        mask
    }

    fn append_selected(
        output: &mut Vec<f32>,
        frame: &[f32],
        channels: &[usize],
        square_count: usize,
    ) {
        for channel in channels {
            let start = channel * square_count;
            output.extend_from_slice(&frame[start..start + square_count]);
        }
    }

    fn assemble_input(
        &mut self,
        color: Color,
        move_count: u16,
        frame: &[f32],
        config: &DriverConfig,
    ) -> Vec<f32> {
        if !config.assemble_inputs {
            return Vec::new();
        }
        let color_index = DriverConfig::color_index(color);
        let history = &mut self.history[color_index];
        history.push_back(frame.to_vec());
        while history.len() > config.history_frames + 1 {
            history.pop_front();
        }
        let real_history = &mut self.real_history[color_index];
        if config.real_history_frames > 0
            && self.real_last_move_count[color_index] != Some(move_count)
        {
            real_history.push_back(frame.to_vec());
            while real_history.len() > config.real_history_frames + 1 {
                real_history.pop_front();
            }
            self.real_last_move_count[color_index] = Some(move_count);
        }

        let mut input = Vec::with_capacity(config.input_channels * config.square_count);
        let available_real = real_history.len().saturating_sub(1);
        let real_take = available_real.min(config.real_history_frames);
        input.resize(
            (config.real_history_frames - real_take)
                * config.real_history_channels.len()
                * config.square_count,
            0.0,
        );
        for historical in real_history
            .iter()
            .take(available_real)
            .skip(available_real - real_take)
        {
            Self::append_selected(
                &mut input,
                historical,
                &config.real_history_channels,
                config.square_count,
            );
        }

        let available = history.len().saturating_sub(1);
        let take = available.min(config.history_frames);
        input.resize(
            input.len()
                + (config.history_frames - take)
                    * config.history_channels.len()
                    * config.square_count,
            0.0,
        );
        for historical in history.iter().take(available).skip(available - take) {
            Self::append_selected(
                &mut input,
                historical,
                &config.history_channels,
                config.square_count,
            );
        }
        Self::append_selected(
            &mut input,
            frame,
            &config.current_channels,
            config.square_count,
        );
        debug_assert_eq!(input.len(), config.input_channels * config.square_count);
        input
    }

    fn observe(
        &mut self,
        slot_index: usize,
        config: &DriverConfig,
    ) -> Result<Option<ObservationRow>, String> {
        if self.pending.is_some() {
            return Err("observe_batch called twice without apply_batch".to_string());
        }
        let color = self.game.position().side_to_move();
        if config.last_check {
            self.refresh_last_check(color, config);
        }
        let frame = self.encode_frame(color, config);
        let opponent_board = self.opponent_board(color, config);
        let mask = self.legal_mask(color, config);
        if !mask.iter().any(|allowed| *allowed != 0) {
            self.result_black = Some(if color == Color::Black { -1 } else { 1 });
            return Ok(None);
        }
        let fouls = self.game.fouls();
        let (fouls_own, fouls_opp) = if color == Color::Black {
            (fouls[0], fouls[1])
        } else {
            (fouls[1], fouls[0])
        };
        let first_move = self.side[DriverConfig::color_index(color)]
            .last_real_move
            .is_none();
        let move_count = self.move_count();
        let input = self.assemble_input(color, move_count, &frame, config);
        let frame_bits = frame.iter().map(|value| f32_to_f16_bits(*value)).collect();
        self.pending = Some(PendingStep {
            color,
            frame_bits,
            mask: mask.clone(),
            fouls_own: fouls_own as i16,
            fouls_opp: fouls_opp as i16,
            ply: self.ply,
            move_count,
            first_move,
            opponent_board,
        });
        Ok(Some(ObservationRow {
            slot_index,
            frame,
            mask,
            color: DriverConfig::color_index(color) as u8,
            move_count,
            ply: self.ply,
            first_move: u8::from(first_move),
            input,
        }))
    }

    fn apply(
        &mut self,
        action: usize,
        behavior_prob: f32,
        step_payload: &[f32],
        config: &DriverConfig,
    ) -> Result<(i8, u8, u8), String> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| "apply_batch called before observe_batch".to_string())?;
        if pending.mask.get(action).copied() != Some(1) {
            return Err(format!(
                "action {action} is not present in the current legal mask"
            ));
        }
        let engine_action = config
            .policy_action_to_engine(action, pending.color)
            .ok_or_else(|| format!("policy action {action} cannot be mapped to the engine"))?;
        let setting = self.view_setting(config);
        let mv = action_index_to_move(self.game.position(), setting.is_tsuitate, engine_action)
            .ok_or_else(|| format!("engine action {engine_action} cannot be decoded"))?;
        let captured_board_kind = match mv {
            Move::Normal { to, .. } => self
                .game
                .position()
                .piece_at(to)
                .map(|piece| piece.piece_kind()),
            Move::Drop { .. } => None,
        };
        let side_index = DriverConfig::color_index(pending.color);
        let is_banned_first_move = config.first_move_foul_loss
            && pending.first_move
            && config.banned_first_actions.contains(&action);
        // env は手番側の観測ごとに盤面・利きを控える。観測から着手までは局面が
        // 変わらないので、着手直前に取っても同じ。
        let before = config
            .king_candidate
            .then(|| self.own_view(pending.color, config));
        // env.apply の before_reach[opponent]: 着手の直前の盤面での相手の利き数。本手なら相手の
        // premove_attack にする。
        let opponent_premove = config.premove_attack.then(|| {
            let opponent = pending.color.flip();
            (
                self.game.attack_counts(opponent, true, None),
                self.game.attack_counts(opponent, true, Some(1)),
            )
        });
        // env.apply の before_counts[color]: 着手の直前の盤面での手番側の利き数。本手なら着手後の
        // 利き数と組にして手番側の last_real_attack にする。
        let own_before = config
            .last_real_attack
            .then(|| self.game.attack_counts(pending.color, true, None));
        let moved = self.game.make_move_raw(mv);
        self.ply = self.ply.saturating_add(1);

        let (info, result_black) = if is_banned_first_move {
            (
                Info::LossByFoul,
                Some(if pending.color == Color::Black { -1 } else { 1 }),
            )
        } else if !moved {
            if !config.foul_free {
                return Err(format!("engine rejected visible action {engine_action}"));
            }
            for equivalent in config.same_foul_class(action) {
                self.foul_excluded[equivalent] = true;
            }
            self.side[side_index].king_candidate = None;
            (Info::None, None)
        } else {
            let info = self
                .game
                .last_info()
                .ok_or_else(|| "engine accepted an action without last_info".to_string())?;
            self.side[side_index].self_last_check = info == Info::Check;
            if matches!(info, Info::Foul | Info::FoulUnderCheck) {
                self.side[side_index].turn_fouled = true;
                if config.foul_mask {
                    for equivalent in config.same_foul_class(action) {
                        self.foul_excluded[equivalent] = true;
                    }
                }
                self.turn_fouls.push(mv);
            } else {
                self.side[side_index].last_turn_fouled = self.side[side_index].turn_fouled;
                self.side[side_index].turn_fouled = false;
                self.foul_excluded.fill(false);
                self.turn_fouls.clear();
                let kind = self
                    .game
                    .position()
                    .piece_at(move_to(mv))
                    .map(|piece| piece.piece_kind());
                let compact_kind = action % config.actions_per_square;
                let promoted = compact_kind >= config.compact_move_directions
                    && compact_kind < config.compact_drop_kind_base;
                let capture_kind = self.game.last_capture_piece_kind();
                let side = &mut self.side[side_index];
                side.last_real_move = Some(mv);
                side.last_real_kind = kind;
                side.last_real_promoted = promoted;
                side.my_capture_kind = capture_kind;
                side.my_capture_to = Some(move_to(mv));
                if let Some(before) = own_before {
                    let after = self.game.attack_counts(pending.color, true, None);
                    self.side[side_index].last_real_attack = Some((before, after));
                }
                if let Some(premove) = opponent_premove {
                    self.side[1 - side_index].premove_attack = Some(premove);
                }
                if let Some(capture_kind) = capture_kind {
                    self.last_capture_kind = Some(capture_kind);
                    self.last_capture_board_kind = captured_board_kind.or(Some(capture_kind));
                    self.last_capture_to = Some(move_to(mv));
                } else {
                    self.last_capture_kind = None;
                    self.last_capture_board_kind = None;
                    self.last_capture_to = None;
                }
            }
            self.side[side_index].king_candidate = match before {
                Some(before) if info == Info::Check => {
                    let after = self.own_view(pending.color, config);
                    Some(king_candidate_at_check(&before, &after, config.board_size))
                }
                _ => None,
            };
            if !matches!(info, Info::Foul | Info::FoulUnderCheck) {
                self.side[side_index].kept_king_candidate =
                    self.side[side_index].king_candidate.clone();
            }
            let result = match info {
                Info::Checkmate => Some(if pending.color == Color::Black { 1 } else { -1 }),
                Info::LossByFoul => Some(if pending.color == Color::Black { -1 } else { 1 }),
                Info::Draw => Some(0),
                _ => None,
            };
            (info, result)
        };

        self.buffers.frame_bits.extend(pending.frame_bits);
        self.buffers.opponent_board.extend(pending.opponent_board);
        self.buffers.masks.extend(pending.mask);
        self.buffers.actions.push(action as i16);
        self.buffers.players.push(side_index as u8);
        self.buffers.fouls_own.push(pending.fouls_own);
        self.buffers.fouls_opp.push(pending.fouls_opp);
        self.buffers.plies.push(pending.ply);
        self.buffers.move_counts.push(pending.move_count);
        self.buffers.infos.push(info as u8);
        self.buffers.behavior_probs.push(behavior_prob);
        self.buffers.step_payload.extend_from_slice(step_payload);
        let done = u8::from(result_black.is_some());
        let reward = match result_black {
            Some(0) | None => 0,
            Some(result)
                if (pending.color == Color::Black && result > 0)
                    || (pending.color == Color::White && result < 0) =>
            {
                1
            }
            Some(_) => -1,
        };
        if let Some(result) = result_black {
            self.result_black = Some(result);
        }
        Ok((reward, done, info as u8))
    }
}

fn move_to(mv: Move) -> Square {
    match mv {
        Move::Normal { to, .. } | Move::Drop { to, .. } => to,
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

struct FinishedGame {
    game_index: usize,
    buffers: GameBuffers,
    result_black: i8,
}

#[pyclass(name = "SelfPlayBatch")]
pub(crate) struct PySelfPlayBatch {
    config: DriverConfig,
    game_count: usize,
    batch_size: usize,
    next_game: usize,
    slots: Vec<Option<GameSlot>>,
    finished: Vec<Option<FinishedGame>>,
    pending_slots: Vec<usize>,
    pool: Option<rayon::ThreadPool>,
    taken: bool,
    observe_seconds: f64,
    apply_seconds: f64,
    pack_seconds: f64,
}

/// Concatenates ``parts`` (whose lengths sum to ``total``) into one vector, copying the parts in parallel.
fn concat_parallel<T: Copy + Default + Send + Sync>(parts: Vec<&[T]>, total: usize) -> Vec<T> {
    let mut out = vec![T::default(); total];
    let mut rest = out.as_mut_slice();
    let mut targets = Vec::with_capacity(parts.len());
    for part in &parts {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(part.len());
        targets.push(head);
        rest = tail;
    }
    assert!(rest.is_empty(), "parts do not fill the packed column");
    targets
        .into_par_iter()
        .zip(parts.into_par_iter())
        .for_each(|(target, part)| target.copy_from_slice(part));
    out
}

#[pymethods]
impl PySelfPlayBatch {
    #[new]
    #[pyo3(signature = (
        game_count,
        batch_size,
        initial_sfen,
        game_kind,
        promotion_rank,
        initial_fouls,
        draw_move_count,
        foul_mask,
        foul_free,
        ban_first_moves,
        banned_first_actions,
        first_move_foul_loss,
        board_size,
        actions_per_square,
        action_count,
        engine_board_stride,
        engine_actions_per_square,
        engine_kinds,
        compact_move_directions,
        compact_drop_kind_base,
        output_to_engine_square,
        plane_writers,
        assemble_inputs,
        history_frames,
        history_channels,
        real_history_frames,
        real_history_channels,
        current_channels,
        thread_count=None,
        step_payload_width=0,
        initial_states=None,
        foul_mask2=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        game_count: usize,
        batch_size: usize,
        initial_sfen: String,
        game_kind: u8,
        promotion_rank: u8,
        initial_fouls: i8,
        draw_move_count: u16,
        foul_mask: bool,
        foul_free: bool,
        ban_first_moves: bool,
        banned_first_actions: Vec<usize>,
        first_move_foul_loss: bool,
        board_size: usize,
        actions_per_square: usize,
        action_count: usize,
        engine_board_stride: usize,
        engine_actions_per_square: usize,
        engine_kinds: Vec<usize>,
        compact_move_directions: usize,
        compact_drop_kind_base: usize,
        output_to_engine_square: Vec<usize>,
        plane_writers: Vec<(String, usize)>,
        assemble_inputs: bool,
        history_frames: usize,
        history_channels: Vec<usize>,
        real_history_frames: usize,
        real_history_channels: Vec<usize>,
        current_channels: Vec<usize>,
        thread_count: Option<usize>,
        step_payload_width: usize,
        initial_states: Option<Vec<PyInitialState>>,
        foul_mask2: Option<Vec<(bool, bool)>>,
    ) -> PyResult<Self> {
        if game_count == 0 {
            return Err(PyValueError::new_err("game_count must be positive"));
        }
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be positive"));
        }
        if board_size == 0 || actions_per_square == 0 || engine_actions_per_square == 0 {
            return Err(PyValueError::new_err(
                "board and action dimensions must be positive",
            ));
        }
        let square_count = board_size
            .checked_mul(board_size)
            .ok_or_else(|| PyValueError::new_err("board size overflow"))?;
        if action_count != square_count * actions_per_square {
            return Err(PyValueError::new_err(
                "action_count does not match board dimensions",
            ));
        }
        if engine_kinds.len() != actions_per_square {
            return Err(PyValueError::new_err(
                "engine_kinds must have actions_per_square entries",
            ));
        }
        if output_to_engine_square.len() != square_count {
            return Err(PyValueError::new_err(
                "output_to_engine_square has the wrong length",
            ));
        }
        let engine_square_count = engine_board_stride
            .checked_mul(engine_board_stride)
            .ok_or_else(|| PyValueError::new_err("engine board stride overflow"))?;
        let mut engine_to_output_square = vec![None; engine_square_count];
        for (output, engine) in output_to_engine_square.iter().copied().enumerate() {
            if engine >= engine_square_count || engine_to_output_square[engine].is_some() {
                return Err(PyValueError::new_err("output/engine square map is invalid"));
            }
            engine_to_output_square[engine] = Some(output);
        }
        let mut engine_to_compact_kind = vec![None; engine_actions_per_square];
        for (compact, engine) in engine_kinds.iter().copied().enumerate() {
            if engine >= engine_actions_per_square || engine_to_compact_kind[engine].is_some() {
                return Err(PyValueError::new_err("engine kind map is invalid"));
            }
            engine_to_compact_kind[engine] = Some(compact);
        }
        let mut ordered = plane_writers;
        ordered.sort_by_key(|(_, index)| *index);
        if ordered
            .iter()
            .enumerate()
            .any(|(expected, (_, actual))| expected != *actual)
        {
            return Err(PyValueError::new_err(
                "plane writer indices must be contiguous",
            ));
        }
        let writers = ordered
            .iter()
            .map(|(name, _)| PlaneWriter::parse(name))
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        let king_candidate = writers.iter().any(|writer| {
            matches!(
                writer,
                PlaneWriter::KingCandidate
                    | PlaneWriter::KeptKingCandidateCertain
                    | PlaneWriter::KeptKingCandidateWithFar
                    | PlaneWriter::KeptKingCandidateFarOnly
                    | PlaneWriter::LastCheckKingCandidateCertain
                    | PlaneWriter::LastCheckKingCandidateFarOnly
                    | PlaneWriter::LastCheckAttackNear
            )
        });
        let last_check = writers.iter().any(|writer| {
            matches!(
                writer,
                PlaneWriter::LastCheckKingCandidateCertain
                    | PlaneWriter::LastCheckKingCandidateFarOnly
                    | PlaneWriter::LastCheckAttackNear
            )
        });
        let premove_attack = writers.iter().any(|writer| {
            matches!(
                writer,
                PlaneWriter::PremoveAttackNear
                    | PlaneWriter::PremoveAttackFarUnknown
                    | PlaneWriter::PremoveAttackDiffMinus
                    | PlaneWriter::PremoveAttackDiffPlus
            )
        });
        let near_attack = writers.iter().any(|writer| {
            matches!(
                writer,
                PlaneWriter::AttackNear
                    | PlaneWriter::AttackFarUnknown
                    | PlaneWriter::PremoveAttackNear
                    | PlaneWriter::PremoveAttackFarUnknown
            )
        });
        let last_real_attack = writers.iter().any(|writer| {
            matches!(
                writer,
                PlaneWriter::LastRealAttackDiffPlus | PlaneWriter::LastRealAttackDiffMinus
            )
        });
        if history_channels
            .iter()
            .chain(real_history_channels.iter())
            .chain(current_channels.iter())
            .any(|channel| *channel >= writers.len())
        {
            return Err(PyValueError::new_err(
                "input assembly channel is out of range",
            ));
        }
        let input_channels = history_frames
            .checked_mul(history_channels.len())
            .and_then(|value| {
                real_history_frames
                    .checked_mul(real_history_channels.len())
                    .and_then(|real| value.checked_add(real))
            })
            .and_then(|value| value.checked_add(current_channels.len()))
            .ok_or_else(|| PyValueError::new_err("input channel count overflow"))?;
        if assemble_inputs && input_channels == 0 {
            return Err(PyValueError::new_err(
                "assembled input must contain at least one channel",
            ));
        }
        let banned_first_actions = banned_first_actions.into_iter().collect::<HashSet<_>>();
        if banned_first_actions
            .iter()
            .any(|action| *action >= action_count)
        {
            return Err(PyValueError::new_err("banned first action is out of range"));
        }
        if first_move_foul_loss && foul_free {
            return Err(PyValueError::new_err(
                "first_move_foul_loss and foul_free cannot be enabled together",
            ));
        }
        let foul_mask2: Vec<[bool; 2]> = foul_mask2
            .unwrap_or_default()
            .into_iter()
            .map(|(black, white)| [black, white])
            .collect();
        if !foul_mask2.is_empty() && foul_mask2.len() != game_count {
            return Err(PyValueError::new_err(
                "foul_mask2 must have game_count entries",
            ));
        }
        if foul_free && foul_mask2.iter().flatten().any(|enabled| *enabled) {
            return Err(PyValueError::new_err(
                "foul_mask2 and foul_free cannot be enabled together",
            ));
        }
        let piece_totals = PieceTotals::from_position(
            GameApi::new(
                &initial_sfen,
                game_kind,
                true,
                promotion_rank,
                initial_fouls,
                initial_fouls,
                draw_move_count,
                None,
            )
            .map_err(|error| PyValueError::new_err(error.to_string()))?
            .position(),
        );
        let mut config = DriverConfig {
            initial_sfen,
            game_kind,
            promotion_rank,
            initial_fouls,
            draw_move_count,
            foul_mask,
            foul_mask2,
            piece_totals,
            foul_free,
            ban_first_moves,
            banned_first_actions,
            first_move_foul_loss,
            board_size,
            square_count,
            actions_per_square,
            action_count,
            engine_board_stride,
            engine_actions_per_square,
            engine_kinds,
            engine_to_compact_kind,
            compact_move_directions,
            compact_drop_kind_base,
            output_to_engine_square,
            engine_to_output_square,
            writers,
            king_candidate,
            last_check,
            near_attack,
            premove_attack,
            last_real_attack,
            assemble_inputs,
            history_frames,
            history_channels,
            real_history_frames,
            real_history_channels,
            current_channels,
            input_channels,
            step_payload_width,
            initial_states: None,
        };
        if let Some(states) = initial_states {
            if states.len() != game_count {
                return Err(PyValueError::new_err(
                    "initial_states must have game_count entries",
                ));
            }
            if config.ban_first_moves || config.first_move_foul_loss {
                return Err(PyValueError::new_err(
                    "initial_states cannot be combined with ban_first_moves or first_move_foul_loss",
                ));
            }
            let parsed = states
                .into_iter()
                .map(|state| InitialState::parse(state, &config))
                .collect::<Result<Vec<_>, _>>()
                .map_err(PyValueError::new_err)?;
            config.initial_states = Some(parsed);
        }
        let pool = thread_count
            .map(|threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            })
            .transpose()?;
        let active_count = game_count.min(batch_size);
        let mut slots = Vec::with_capacity(batch_size);
        for game_index in 0..active_count {
            slots.push(Some(
                GameSlot::new(game_index, &config).map_err(PyValueError::new_err)?,
            ));
        }
        slots.resize_with(batch_size, || None);
        let finished = (0..game_count).map(|_| None).collect();
        Ok(Self {
            config,
            game_count,
            batch_size,
            next_game: active_count,
            slots,
            finished,
            pending_slots: Vec::new(),
            pool,
            taken: false,
            observe_seconds: 0.0,
            apply_seconds: 0.0,
            pack_seconds: 0.0,
        })
    }

    #[getter]
    fn done(&self) -> bool {
        self.finished.iter().all(Option::is_some)
    }

    #[getter]
    fn completed_games(&self) -> usize {
        self.finished.iter().filter(|game| game.is_some()).count()
    }

    #[getter]
    fn frame_channels(&self) -> usize {
        self.config.writers.len()
    }

    /// 局ごとの結果 (先手から見て 1・0・-1)。未終局の局は None。
    fn results(&self) -> Vec<Option<i8>> {
        let mut results: Vec<Option<i8>> = self
            .finished
            .iter()
            .map(|game| game.as_ref().map(|game| game.result_black))
            .collect();
        for slot in self.slots.iter().flatten() {
            if let Some(result) = slot.result_black {
                results[slot.game_index] = Some(result);
            }
        }
        results
    }

    /// With ``frame_bits``, frames are returned as float16 bits (``uint16``, the same values ``take_records`` packs as ``frame_bits``).
    #[pyo3(signature = (frame_bits=false))]
    fn observe_batch<'py>(
        &mut self,
        py: Python<'py>,
        frame_bits: bool,
    ) -> PyResult<(
        Bound<'py, PyAny>,
        Bound<'py, PyArray4<f32>>,
        Bound<'py, PyArray2<u8>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let started = Instant::now();
        if !self.pending_slots.is_empty() {
            return Err(PyRuntimeError::new_err(
                "observe_batch called before applying the previous batch",
            ));
        }
        let results = py.detach(|| {
            let config = &self.config;
            let slots = &mut self.slots;
            let mut build = || {
                slots
                    .par_iter_mut()
                    .enumerate()
                    .filter_map(|(slot_index, slot)| {
                        slot.as_mut().map(|slot| slot.observe(slot_index, config))
                    })
                    .collect::<Vec<_>>()
            };
            if let Some(pool) = &self.pool {
                pool.install(build)
            } else {
                build()
            }
        });
        let mut rows = Vec::new();
        for result in results {
            if let Some(row) = result.map_err(PyRuntimeError::new_err)? {
                rows.push(row);
            }
        }
        self.finish_completed_slots()?;
        rows.sort_by_key(|row| row.slot_index);
        self.pending_slots = rows.iter().map(|row| row.slot_index).collect();
        let row_count = rows.len();
        let frame_size = self.config.writers.len() * self.config.square_count;
        let input_size = self.config.input_channels * self.config.square_count;
        let action_count = self.config.action_count;
        let slots = &self.slots;
        // Concatenate the rows without holding the GIL.
        let (frames, bits, inputs, masks, slot_ids, colors, move_counts, plies, first_moves) =
            py.detach(move || {
                let mut frames = Vec::with_capacity(if frame_bits { 0 } else { row_count * frame_size });
                let mut bits = Vec::with_capacity(if frame_bits { row_count * frame_size } else { 0 });
                let mut inputs = Vec::with_capacity(row_count * input_size);
                let mut masks = Vec::with_capacity(row_count * action_count);
                let mut slot_ids = Vec::with_capacity(row_count);
                let mut colors = Vec::with_capacity(row_count);
                let mut move_counts = Vec::with_capacity(row_count);
                let mut plies = Vec::with_capacity(row_count);
                let mut first_moves = Vec::with_capacity(row_count);
                for row in rows {
                    if frame_bits {
                        let pending = slots[row.slot_index]
                            .as_ref()
                            .and_then(|slot| slot.pending.as_ref())
                            .expect("an observed slot holds its pending step");
                        bits.extend_from_slice(&pending.frame_bits);
                    } else {
                        frames.extend(row.frame);
                    }
                    inputs.extend(row.input);
                    masks.extend(row.mask);
                    slot_ids.push(row.slot_index as i64);
                    colors.push(row.color as i64);
                    move_counts.push(row.move_count as i64);
                    plies.push(row.ply as i64);
                    first_moves.push(row.first_move);
                }
                (frames, bits, inputs, masks, slot_ids, colors, move_counts, plies, first_moves)
            });
        let frame_shape = (
            row_count,
            self.config.writers.len(),
            self.config.board_size,
            self.config.board_size,
        );
        let frames = if frame_bits {
            Array4::from_shape_vec(frame_shape, bits)
                .expect("observation frame shape is internally consistent")
                .into_pyarray(py)
                .into_any()
        } else {
            Array4::from_shape_vec(frame_shape, frames)
                .expect("observation frame shape is internally consistent")
                .into_pyarray(py)
                .into_any()
        };
        let result = (
            frames,
            Array4::from_shape_vec(
                (
                    row_count,
                    if self.config.assemble_inputs {
                        self.config.input_channels
                    } else {
                        0
                    },
                    self.config.board_size,
                    self.config.board_size,
                ),
                inputs,
            )
            .expect("assembled input shape is internally consistent")
            .into_pyarray(py),
            Array2::from_shape_vec((row_count, self.config.action_count), masks)
                .expect("legal mask shape is internally consistent")
                .into_pyarray(py),
            Array1::from_vec(slot_ids).into_pyarray(py),
            Array1::from_vec(colors).into_pyarray(py),
            Array1::from_vec(move_counts).into_pyarray(py),
            Array1::from_vec(plies).into_pyarray(py),
            Array1::from_vec(first_moves).into_pyarray(py),
        );
        self.observe_seconds += started.elapsed().as_secs_f64();
        Ok(result)
    }

    #[pyo3(signature = (actions, behavior_probs, step_payload=None))]
    fn apply_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<usize>,
        behavior_probs: Vec<f32>,
        step_payload: Option<PyReadonlyArray2<'py, f32>>,
    ) -> PyResult<(
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let started = Instant::now();
        if actions.len() != self.pending_slots.len() || behavior_probs.len() != actions.len() {
            return Err(PyValueError::new_err(
                "actions and behavior_probs must match the observed batch length",
            ));
        }
        let width = self.config.step_payload_width;
        let step_payload: Vec<f32> = match step_payload {
            Some(array) => {
                let view = array.as_array();
                if view.dim() != (actions.len(), width) {
                    return Err(PyValueError::new_err(
                        "step_payload must have shape (observed batch length, step_payload_width)",
                    ));
                }
                view.iter().copied().collect()
            }
            None if width == 0 => Vec::new(),
            None => {
                return Err(PyValueError::new_err(
                    "step_payload is required when step_payload_width is positive",
                ));
            }
        };
        let mut action_by_slot = vec![None; self.batch_size];
        for (row, slot_index) in self.pending_slots.iter().copied().enumerate() {
            action_by_slot[slot_index] = Some((actions[row], behavior_probs[row], row));
        }
        let config = &self.config;
        let slots = &mut self.slots;
        let step_payload = &step_payload;
        let mut apply = || {
            slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(slot_index, slot)| {
                    let (action, probability, row) = action_by_slot[slot_index]?;
                    let payload = &step_payload[row * width..(row + 1) * width];
                    Some(match slot.as_mut() {
                        Some(slot) => slot.apply(action, probability, payload, config),
                        None => Err("observed slot disappeared before apply".to_string()),
                    })
                })
                .collect::<Vec<_>>()
        };
        let results = py.detach(|| {
            if let Some(pool) = &self.pool {
                pool.install(apply)
            } else {
                apply()
            }
        });
        let mut rewards = Vec::with_capacity(results.len());
        let mut dones = Vec::with_capacity(results.len());
        let mut infos = Vec::with_capacity(results.len());
        for result in results {
            let (reward, done, info) = result.map_err(PyRuntimeError::new_err)?;
            rewards.push(reward);
            dones.push(done);
            infos.push(info);
        }
        self.pending_slots.clear();
        self.finish_completed_slots()?;
        let result = (
            Array1::from_vec(rewards).into_pyarray(py),
            Array1::from_vec(dones).into_pyarray(py),
            Array1::from_vec(infos).into_pyarray(py),
        );
        self.apply_seconds += started.elapsed().as_secs_f64();
        Ok(result)
    }

    /// Packs every game of this batch, followed by the games of each batch in ``others`` (in order), into one set
    /// of arrays. The batches must share the observation and action layout.
    #[pyo3(signature = (others=Vec::new()))]
    fn take_records<'py>(
        &mut self,
        py: Python<'py>,
        mut others: Vec<PyRefMut<'py, PySelfPlayBatch>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let started = Instant::now();
        let mut games = self.take_finished_games()?;
        for other in others.iter_mut() {
            let (mine, theirs) = (&self.config, &other.config);
            if mine.writers.len() != theirs.writers.len()
                || mine.board_size != theirs.board_size
                || mine.square_count != theirs.square_count
                || mine.action_count != theirs.action_count
                || mine.step_payload_width != theirs.step_payload_width
            {
                return Err(PyValueError::new_err(
                    "take_records: the batches do not share the observation and action layout",
                ));
            }
            games.extend(other.take_finished_games()?);
        }
        struct PackedColumns {
            frames: Vec<u16>,
            masks: Vec<u8>,
            actions: Vec<i16>,
            players: Vec<u8>,
            fouls_own: Vec<i16>,
            fouls_opp: Vec<i16>,
            plies: Vec<u16>,
            move_counts: Vec<u16>,
            infos: Vec<u8>,
            behavior_probs: Vec<f32>,
            step_payloads: Vec<f32>,
            opponent_boards: Vec<u8>,
            rewards: Vec<f32>,
            offsets: Vec<i64>,
            results: Vec<i8>,
        }
        let game_count = games.len();
        let frame_size = self.config.writers.len() * self.config.square_count;
        let action_count = self.config.action_count;
        let payload_width = self.config.step_payload_width;
        let square_count = self.config.square_count;
        let pool = &self.pool;
        // Pack without holding the GIL: frames and masks (the large columns) are copied game by game into
        // preallocated buffers on the driver's thread pool; the other columns are reserved for the total step count.
        let columns = py
            .detach(move || -> Result<PackedColumns, String> {
                let total: usize = games.iter().map(|game| game.buffers.steps()).sum();
                let build = || {
                    (
                        concat_parallel(
                            games.iter().map(|game| game.buffers.frame_bits.as_slice()).collect(),
                            total * frame_size,
                        ),
                        concat_parallel(
                            games.iter().map(|game| game.buffers.masks.as_slice()).collect(),
                            total * action_count,
                        ),
                    )
                };
                let (frames, masks) = if let Some(pool) = pool {
                    pool.install(build)
                } else {
                    build()
                };
                let mut columns = PackedColumns {
                    frames,
                    masks,
                    actions: Vec::with_capacity(total),
                    players: Vec::with_capacity(total),
                    fouls_own: Vec::with_capacity(total),
                    fouls_opp: Vec::with_capacity(total),
                    plies: Vec::with_capacity(total),
                    move_counts: Vec::with_capacity(total),
                    infos: Vec::with_capacity(total),
                    behavior_probs: Vec::with_capacity(total),
                    step_payloads: Vec::with_capacity(total * payload_width),
                    opponent_boards: Vec::with_capacity(total * square_count),
                    rewards: Vec::with_capacity(total),
                    offsets: Vec::with_capacity(game_count + 1),
                    results: Vec::with_capacity(game_count),
                };
                columns.offsets.push(0);
                for finished in games {
                    let steps = finished.buffers.steps();
                    columns.actions.extend(finished.buffers.actions);
                    columns.players.extend(finished.buffers.players);
                    columns.fouls_own.extend(finished.buffers.fouls_own);
                    columns.fouls_opp.extend(finished.buffers.fouls_opp);
                    columns.plies.extend(finished.buffers.plies);
                    columns.move_counts.extend(finished.buffers.move_counts);
                    columns.infos.extend(finished.buffers.infos);
                    columns.behavior_probs.extend(finished.buffers.behavior_probs);
                    columns.step_payloads.extend(finished.buffers.step_payload);
                    columns.opponent_boards.extend(finished.buffers.opponent_board);
                    let previous = columns.rewards.len();
                    columns.rewards.resize(previous + steps, 0.0);
                    if steps > 0 {
                        columns.rewards[previous + steps - 1] = finished.result_black as f32;
                    }
                    columns.offsets.push((previous + steps) as i64);
                    columns.results.push(finished.result_black);
                }
                Ok(columns)
            })
            .map_err(PyRuntimeError::new_err)?;
        let PackedColumns {
            frames,
            masks,
            actions,
            players,
            fouls_own,
            fouls_opp,
            plies,
            move_counts,
            infos,
            behavior_probs,
            step_payloads,
            opponent_boards,
            rewards,
            offsets,
            results,
        } = columns;
        let total_steps = actions.len();
        let packed = PyDict::new(py);
        packed.set_item(
            "frame_bits",
            Array4::from_shape_vec(
                (
                    total_steps,
                    self.config.writers.len(),
                    self.config.board_size,
                    self.config.board_size,
                ),
                frames,
            )
            .expect("packed frame shape is internally consistent")
            .into_pyarray(py),
        )?;
        packed.set_item(
            "masks",
            Array2::from_shape_vec((total_steps, self.config.action_count), masks)
                .expect("packed mask shape is internally consistent")
                .into_pyarray(py),
        )?;
        packed.set_item("actions", Array1::from_vec(actions).into_pyarray(py))?;
        packed.set_item("players", Array1::from_vec(players).into_pyarray(py))?;
        packed.set_item("fouls_own", Array1::from_vec(fouls_own).into_pyarray(py))?;
        packed.set_item("fouls_opp", Array1::from_vec(fouls_opp).into_pyarray(py))?;
        packed.set_item("plies", Array1::from_vec(plies).into_pyarray(py))?;
        packed.set_item(
            "move_counts",
            Array1::from_vec(move_counts).into_pyarray(py),
        )?;
        packed.set_item("infos", Array1::from_vec(infos).into_pyarray(py))?;
        packed.set_item(
            "behavior_probs",
            Array1::from_vec(behavior_probs).into_pyarray(py),
        )?;
        packed.set_item(
            "step_payload",
            Array2::from_shape_vec((total_steps, self.config.step_payload_width), step_payloads)
                .expect("packed step payload shape is internally consistent")
                .into_pyarray(py),
        )?;
        packed.set_item(
            "opponent_board",
            Array2::from_shape_vec((total_steps, self.config.square_count), opponent_boards)
                .expect("packed opponent board shape is internally consistent")
                .into_pyarray(py),
        )?;
        packed.set_item("rewards", Array1::from_vec(rewards).into_pyarray(py))?;
        packed.set_item("offsets", Array1::from_vec(offsets).into_pyarray(py))?;
        packed.set_item("result_black", Array1::from_vec(results).into_pyarray(py))?;
        self.pack_seconds += started.elapsed().as_secs_f64();
        Ok(packed)
    }

    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let timings = PyDict::new(py);
        timings.set_item("observe_seconds", self.observe_seconds)?;
        timings.set_item("apply_seconds", self.apply_seconds)?;
        timings.set_item("pack_seconds", self.pack_seconds)?;
        Ok(timings)
    }
}

impl PySelfPlayBatch {
    /// Takes the finished games in game order (``take_records`` may only take them once).
    fn take_finished_games(&mut self) -> PyResult<Vec<FinishedGame>> {
        if !self.done() {
            return Err(PyRuntimeError::new_err(
                "take_records requires every requested game to be complete",
            ));
        }
        if self.taken {
            return Err(PyRuntimeError::new_err(
                "take_records may only be called once",
            ));
        }
        self.taken = true;
        let mut games = Vec::with_capacity(self.finished.len());
        for (expected, game) in self.finished.iter_mut().enumerate() {
            let finished = game
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("missing finished game"))?;
            if finished.game_index != expected {
                return Err(PyRuntimeError::new_err("finished game order is corrupted"));
            }
            games.push(finished);
        }
        Ok(games)
    }

    fn finish_completed_slots(&mut self) -> PyResult<()> {
        for slot_index in 0..self.slots.len() {
            let should_finish = self.slots[slot_index]
                .as_ref()
                .is_some_and(|slot| slot.result_black.is_some());
            if !should_finish {
                continue;
            }
            let slot = self.slots[slot_index]
                .take()
                .expect("checked occupied slot");
            let result_black = slot.result_black.expect("checked terminal slot");
            let game_index = slot.game_index;
            self.finished[game_index] = Some(FinishedGame {
                game_index,
                buffers: slot.buffers,
                result_black,
            });
            if self.next_game < self.game_count {
                let replacement =
                    GameSlot::new(self.next_game, &self.config).map_err(PyRuntimeError::new_err)?;
                self.slots[slot_index] = Some(replacement);
                self.next_game += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_plane_writer() {
        assert!(PlaneWriter::parse("unknown").is_err());
    }

    #[test]
    fn half_conversion_preserves_feature_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
    }
}
