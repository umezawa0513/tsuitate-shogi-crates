//! 観測から反則と確定する手(マスク 2)。
//!
//! 規則は tempakyousuke/tsuitate-bot @ 15a80afe の `src/rl/action.rs`(`MASK_VERSION` 6)と
//! `docs/rl-deepnash-design.md` の「行動マスク」の規則を、このエンジンの型で書いたもの(参照元のコードは
//! 写していない)。規則の名前(A1〜A4・B1〜B6)は `PLAN_definite_foul_mask.md` 由来。
//!
//! - A1〜A4: 公式 crate の反則の履歴によるマスク(`ActionHistory`)が落とす手。`legal_action_indices_for_position`
//!   をそのまま呼び、履歴の部分ごとに呼び分けてどの規則で落ちたかを分ける。
//!   - A1 直前に取られたマスへの打ち
//!   - A2 打ちの反則のマスへの打ち(歩以外の反則なら全駒種、歩の反則ならその歩打ちだけ)
//!   - A3 反則した移動の成/不成
//!   - A4 王手中でないとき、飛び駒の移動の反則と同じ移動元・同じ向きのより遠い移動
//! - B1〜B6: ここで書いた規則。
//!   - B1 直前に取られたマスを通り抜ける移動(そのマスには相手の着手駒がいる)
//!   - B2 王手中でないときの打ちの反則のマスを通り抜ける移動(打ち歩詰めは考慮せず、歩打ちの反則も含める)
//!   - B3 王手中でないときの間が 1 マスの飛び越えの反則(移動元がピンされえないもの)の、間のマスへの打ちと
//!     そこを通り抜ける移動
//!   - B4 王手中に、王手駒がいうるマスの仮説のどれに対しても王手を解消しない手
//!   - B5 B4 の駒を取った開き王手の仮説を、移動の途中の自駒の遮りで絞って増えた分
//!   - B6 さらに、相手が持ち得る駒種(自分の盤上駒と持駒で総数を使い切った駒種を除く)の動きで絞って増えた分
//!
//! 入力は手番側に見える情報だけにする: 盤面からは手番側の駒と持駒だけを写し(`own_position`)、
//! 王手中か・直前の相手の本手が取ったマス・この手番の反則の列・駒の総数は呼び出し側が観測から渡す。
//! どの規則も「真の局面で合法な手を落とさない」ことを条件にしている。例外は打ち歩詰め(B2 と、公式 crate では
//! なく従来の同一反則マスクが落とす打ち)。

use shogi_core::{Bitboard, Color, Move, PartialPosition, Piece, PieceKind, Square};
use shogi_legality_extended::{Setting, from_candidates_without_assertion, is_valid};

use crate::rl::{
    ACTION_COUNT, ActionHistory, FoulAttempt, action_index_to_move,
    legal_action_indices_for_position,
};

/// 規則の名前。index がビットの位置(`1 << index`)。
pub const RULE_NAMES: [&str; 10] = ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "B5", "B6"];
pub const RULE_A1: u16 = 1 << 0;
pub const RULE_A2: u16 = 1 << 1;
pub const RULE_A3: u16 = 1 << 2;
pub const RULE_A4: u16 = 1 << 3;
pub const RULE_B1: u16 = 1 << 4;
pub const RULE_B2: u16 = 1 << 5;
pub const RULE_B3: u16 = 1 << 6;
pub const RULE_B4: u16 = 1 << 7;
pub const RULE_B5: u16 = 1 << 8;
pub const RULE_B6: u16 = 1 << 9;

/// 持駒になる駒種の並び(駒の総数の index)。
const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// 玉から見た 8 方向(筋の差, 段の差)。
const DIRECTIONS: [(i8, i8); 8] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];

/// 対局の駒の総数(持駒になる駒種ごとに、両者の盤上と持駒の合計。成駒は成る前の駒種で数える)。
/// 駒は取られて持駒になり打たれて盤に戻るだけなので、対局中は変わらない。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieceTotals([u8; HAND_KINDS.len()]);

impl PieceTotals {
    /// 対局の初期局面から数える。
    pub fn from_position(position: &PartialPosition) -> Self {
        let mut totals = [0u8; HAND_KINDS.len()];
        for square in Square::all() {
            if let Some(piece) = position.piece_at(square)
                && let Some(index) = hand_kind_index(piece.piece_kind())
            {
                totals[index] = totals[index].saturating_add(1);
            }
        }
        for color in [Color::Black, Color::White] {
            let hand = position.hand_of_a_player(color);
            for (index, kind) in HAND_KINDS.iter().enumerate() {
                totals[index] = totals[index].saturating_add(hand.count(*kind).unwrap_or(0));
            }
        }
        Self(totals)
    }
}

/// 手番側の観測(マスク 2 の入力のうち盤面以外)。
#[derive(Clone, Copy, Debug)]
pub struct FoulMask2Observation<'a> {
    /// この手番が王手を受けているか(直前の相手の本手が王手だったか)。
    pub in_check: bool,
    /// 直前の相手の本手が自駒を取ったマス。
    pub last_lost_piece_square: Option<Square>,
    /// この手番の反則の手。
    pub turn_fouls: &'a [Move],
    pub piece_totals: &'a PieceTotals,
}

fn hand_kind_index(kind: PieceKind) -> Option<usize> {
    let base = kind.unpromote().unwrap_or(kind);
    HAND_KINDS.iter().position(|candidate| *candidate == base)
}

/// 手番側の駒と持駒だけを写した局面(相手の駒・持駒は空)。ついたての候補手の生成は相手の駒を見ないので、
/// この局面の候補手は元の局面の候補手と同じ。
fn own_position(position: &PartialPosition, setting: &Setting) -> PartialPosition {
    let side = position.side_to_move();
    let mut own = PartialPosition::empty();
    own.side_to_move_set(side);
    let mut pieces = position.player_bitboard(side) & setting.board_mask;
    while let Some(square) = pieces.pop() {
        own.piece_set(square, position.piece_at(square));
    }
    *own.hand_of_a_player_mut(side) = position.hand_of_a_player(side);
    own
}

fn shift(
    square: Square,
    (file_delta, rank_delta): (i8, i8),
    steps: i8,
    setting: &Setting,
) -> Option<Square> {
    square
        .shift(file_delta * steps, rank_delta * steps)
        .filter(|square| setting.board_mask.contains(*square))
}

/// `from` から `to` への直線(縦・横・斜め)の向きと距離。直線でなければ None。
fn line(from: Square, to: Square) -> Option<((i8, i8), i8)> {
    let file_delta = to.file() as i8 - from.file() as i8;
    let rank_delta = to.rank() as i8 - from.rank() as i8;
    if (file_delta == 0 && rank_delta == 0)
        || (file_delta != 0 && rank_delta != 0 && file_delta.abs() != rank_delta.abs())
    {
        return None;
    }
    Some((
        (file_delta.signum(), rank_delta.signum()),
        file_delta.abs().max(rank_delta.abs()),
    ))
}

/// `from` と `to` の間(両端を除く)のマス。直線でなければ空。
fn between(from: Square, to: Square) -> Bitboard {
    let mut squares = Bitboard::empty();
    if let Some((direction, distance)) = line(from, to) {
        for step in 1..distance {
            if let Some(square) = from.shift(direction.0 * step, direction.1 * step) {
                squares |= Bitboard::single(square);
            }
        }
    }
    squares
}

/// 何かの駒が `from` から `to` へ 1 手で行けうるか(直線か桂跳びの形。駒種・向き・遮りは見ない)。
fn reachable_shape(from: Square, to: Square) -> bool {
    let file_delta = to.file() as i8 - from.file() as i8;
    let rank_delta = to.rank() as i8 - from.rank() as i8;
    line(from, to).is_some() || (file_delta.abs() == 1 && rank_delta.abs() == 2)
}

/// 王手駒がいうるマスの仮説 1 つ。`direction` は玉から見た向き(桂は None)、`distance` は玉からの距離。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CheckerHypothesis {
    square: Square,
    direction: Option<(i8, i8)>,
    distance: i8,
}

/// 王手駒の仮説の絞り方(参照元の版 2・3・4 に当たる)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HypothesisFilter {
    /// 絞らない(B4)。
    Shape,
    /// 開き王手の移動の途中の自駒の遮りで絞る(B5)。
    OwnBlocks,
    /// さらに相手が持ち得る駒種の動きで絞る(B6)。
    OpponentKinds,
}

struct CheckContext<'a> {
    own: &'a PartialPosition,
    setting: &'a Setting,
    side: Color,
    king: Square,
    own_squares: Bitboard,
    /// 玉から 8 方向に、最初の自駒の手前まで(盤内)のマス。近い順。
    rays: Vec<((i8, i8), Vec<Square>)>,
    /// 相手の桂が玉に王手しうるマス(自駒のマスを除く)。
    knights: Bitboard,
}

impl<'a> CheckContext<'a> {
    fn new(own: &'a PartialPosition, setting: &'a Setting, king: Square) -> Self {
        let side = own.side_to_move();
        let own_squares = own.player_bitboard(side) & setting.board_mask;
        let rays = DIRECTIONS
            .iter()
            .map(|&direction| {
                let mut squares = Vec::new();
                let mut step = 1;
                while let Some(square) = shift(king, direction, step, setting) {
                    if own_squares.contains(square) {
                        break;
                    }
                    squares.push(square);
                    step += 1;
                }
                (direction, squares)
            })
            .collect();
        // 相手の桂が玉に利くマスは、手番側の桂が玉のマスから跳べるマス(向きが逆なので)。
        let knights = from_candidates_without_assertion(
            Bitboard::empty(),
            own,
            Piece::new(PieceKind::Knight, side),
            king.file(),
            king.rank(),
            setting.game_kind,
        ) & setting.board_mask;
        Self {
            own,
            setting,
            side,
            king,
            own_squares,
            rays,
            knights,
        }
    }

    /// 相手が持ち得る駒種(玉と、自分の盤上駒と持駒で総数を使い切っていない駒種とその成駒)。
    fn opponent_kinds(&self, totals: &PieceTotals) -> Vec<PieceKind> {
        let mut own_counts = [0u8; HAND_KINDS.len()];
        let mut pieces = self.own_squares;
        while let Some(square) = pieces.pop() {
            if let Some(piece) = self.own.piece_at(square)
                && let Some(index) = hand_kind_index(piece.piece_kind())
            {
                own_counts[index] = own_counts[index].saturating_add(1);
            }
        }
        let hand = self.own.hand_of_a_player(self.side);
        let mut kinds = vec![PieceKind::King];
        for (index, kind) in HAND_KINDS.iter().enumerate() {
            let own_count = own_counts[index].saturating_add(hand.count(*kind).unwrap_or(0));
            if own_count < totals.0[index] {
                kinds.push(*kind);
                if let Some(promoted) = kind.promote() {
                    kinds.push(promoted);
                }
            }
        }
        kinds
    }

    /// 相手の `kind` の駒が `from` から `to` へ動けるか(駒の動きだけ。途中の遮りは見ない)。
    fn opponent_reaches(&self, kind: PieceKind, from: Square, to: Square) -> bool {
        let opponent = self.side.flip();
        if kind == PieceKind::Pawn {
            // 行き所の無いマスの歩は動けない(エンジンの歩の利きの関数はそのマスでは値が定まらない)。
            let forward = if opponent == Color::Black { -1 } else { 1 };
            if from.shift(0, forward).is_none() {
                return false;
            }
        }
        from_candidates_without_assertion(
            Bitboard::empty(),
            self.own,
            Piece::new(kind, opponent),
            from.file(),
            from.rank(),
            self.setting.game_kind,
        )
        .contains(to)
    }

    /// 王手駒がいうるマスの集合。`captured` は王手した相手の本手が取ったマス。
    fn hypotheses(
        &self,
        captured: Option<Square>,
        filter: HypothesisFilter,
        opponent_kinds: &[PieceKind],
    ) -> Vec<CheckerHypothesis> {
        let ray_hypothesis =
            |direction: (i8, i8), index: usize, square: Square| CheckerHypothesis {
                square,
                direction: Some(direction),
                distance: index as i8 + 1,
            };
        let knight_hypothesis = |square: Square| CheckerHypothesis {
            square,
            direction: None,
            distance: 0,
        };
        let mut hypotheses = Vec::new();
        match captured {
            None => {
                // 王手駒は、玉から 8 方向の最初の自駒の手前までのどこかか、桂の王手のマス。
                for (direction, squares) in &self.rays {
                    hypotheses.extend(
                        squares
                            .iter()
                            .enumerate()
                            .map(|(index, &square)| ray_hypothesis(*direction, index, square)),
                    );
                }
                let mut knights = self.knights;
                while let Some(square) = knights.pop() {
                    hypotheses.push(knight_hypothesis(square));
                }
            }
            Some(captured) => {
                // 直前の自分の本手は合法だったので、相手の本手の前は王手が無かった。王手駒は、取ったマスに
                // 来た着手駒か、着手駒の元のマスが空いて通った飛び駒(開き王手)。
                for (direction, squares) in &self.rays {
                    if let Some(index) = squares.iter().position(|square| *square == captured) {
                        hypotheses.push(ray_hypothesis(*direction, index, captured));
                    }
                }
                if self.knights.contains(captured) {
                    hypotheses.push(knight_hypothesis(captured));
                }
                for (direction, squares) in &self.rays {
                    // 元のマスは玉の筋の上で、その先に飛び駒の入る余地があり、取ったマスへ 1 手で行ける位置。
                    // 玉に近い順に最初の 1 つの先を仮説にすれば、それより遠い元のマスの分も含む。
                    let last = squares.len().saturating_sub(1);
                    let origin = squares[..last].iter().position(|&origin| {
                        origin != captured
                            && reachable_shape(origin, captured)
                            && (filter == HypothesisFilter::Shape
                                || (between(origin, captured) & self.own_squares).is_empty())
                            && (filter != HypothesisFilter::OpponentKinds
                                || opponent_kinds
                                    .iter()
                                    .any(|kind| self.opponent_reaches(*kind, origin, captured)))
                    });
                    if let Some(origin_index) = origin {
                        hypotheses.extend(
                            squares
                                .iter()
                                .enumerate()
                                .skip(origin_index + 1)
                                .map(|(index, &square)| ray_hypothesis(*direction, index, square)),
                        );
                    }
                }
            }
        }
        hypotheses
    }

    /// `mv` が仮説 `hypothesis` の王手を解消しうるか(解消しうる必要条件)。
    fn may_resolve(&self, mv: Move, hypothesis: &CheckerHypothesis) -> bool {
        let interposes = |to: Square| {
            hypothesis.direction.is_some_and(|direction| {
                (1..hypothesis.distance)
                    .any(|step| shift(self.king, direction, step, self.setting) == Some(to))
            })
        };
        match mv {
            Move::Normal { from, to, .. } if from == self.king => {
                if to == hypothesis.square {
                    return true;
                }
                // 2 マス以上離れた筋の上の王手駒は、その筋に利く飛び駒。筋の上の王手駒の側へ 1 マスと、
                // 玉の真後ろ(玉が動くと元のマスが空く)はその利きの中。隣と桂は駒種が分からないので落とさない。
                match hypothesis.direction {
                    Some(direction) if hypothesis.distance >= 2 => {
                        let toward = shift(self.king, direction, 1, self.setting);
                        let behind = shift(self.king, direction, -1, self.setting);
                        toward != Some(to) && behind != Some(to)
                    }
                    _ => true,
                }
            }
            Move::Normal { to, .. } => to == hypothesis.square || interposes(to),
            Move::Drop { to, .. } => interposes(to),
        }
    }

    /// 仮説の集合が空でなく、どの仮説に対しても王手を解消しえない手か。
    fn rules_out(&self, mv: Move, hypotheses: &[CheckerHypothesis]) -> bool {
        !hypotheses.is_empty()
            && hypotheses
                .iter()
                .all(|hypothesis| !self.may_resolve(mv, hypothesis))
    }
}

/// `king` の筋の上で、玉から見て最初の自駒が `square` になる向き(ピンされうる向き)。
fn pin_direction(
    own_squares: Bitboard,
    king: Square,
    square: Square,
    setting: &Setting,
) -> Option<(i8, i8)> {
    DIRECTIONS.iter().copied().find(|&direction| {
        let mut step = 1;
        while let Some(current) = shift(king, direction, step, setting) {
            if own_squares.contains(current) {
                return current == square;
            }
            step += 1;
        }
        false
    })
}

fn engine_actions(
    own: &PartialPosition,
    setting: &Setting,
    history: Option<&ActionHistory<'_>>,
) -> Vec<usize> {
    legal_action_indices_for_position(own, setting, history)
}

/// 公式 crate の `ActionHistory` で、`base` の候補手のうち `history` を渡すと消える手に `rule` を立てる。
fn mark_official(
    rules: &mut [u16],
    base: &[usize],
    own: &PartialPosition,
    setting: &Setting,
    history: &ActionHistory<'_>,
    rule: u16,
) {
    let kept = engine_actions(own, setting, Some(history));
    let mut keep = vec![false; ACTION_COUNT];
    for action in kept {
        keep[action] = true;
    }
    for &action in base {
        if !keep[action] {
            rules[action] |= rule;
        }
    }
}

/// 手番側(`position.side_to_move()`)の見た目上の合法手のうち、マスク 2 が落とす手の engine の行動番号と、
/// 落とした規則のビット(`RULE_*`)。行動番号の昇順。`position` からは手番側の駒と持駒しか読まない。
pub fn foul_mask2_actions(
    position: &PartialPosition,
    setting: &Setting,
    observation: &FoulMask2Observation<'_>,
) -> Vec<(usize, u16)> {
    if !setting.is_tsuitate
        || (observation.turn_fouls.is_empty()
            && observation.last_lost_piece_square.is_none()
            && !observation.in_check)
    {
        return Vec::new();
    }
    let own = own_position(position, setting);
    let side = own.side_to_move();
    let own_squares = own.player_bitboard(side) & setting.board_mask;
    let king = own.king_position(side);
    let base = engine_actions(&own, setting, None);
    if base.is_empty() {
        return Vec::new();
    }
    let mut rules = vec![0u16; ACTION_COUNT];

    // 反則から推論するのは見た目上の合法手の反則だけ(公式 crate と同じ)。
    let fouls: Vec<Move> = observation
        .turn_fouls
        .iter()
        .copied()
        .filter(|foul| is_valid(&own, *foul, setting))
        .collect();
    let drop_fouls: Vec<FoulAttempt> = fouls
        .iter()
        .filter(|foul| matches!(foul, Move::Drop { .. }))
        .map(|foul| FoulAttempt {
            action: *foul,
            in_check_before: Some(observation.in_check),
        })
        .collect();
    let move_fouls: Vec<Move> = fouls
        .iter()
        .copied()
        .filter(|foul| matches!(foul, Move::Normal { .. }))
        .collect();

    // A1〜A4(公式 crate)。
    if let Some(square) = observation.last_lost_piece_square {
        mark_official(
            &mut rules,
            &base,
            &own,
            setting,
            &ActionHistory {
                consecutive_fouls: &[],
                last_lost_piece_square: Some(square),
            },
            RULE_A1,
        );
    }
    if !drop_fouls.is_empty() {
        mark_official(
            &mut rules,
            &base,
            &own,
            setting,
            &ActionHistory {
                consecutive_fouls: &drop_fouls,
                last_lost_piece_square: None,
            },
            RULE_A2,
        );
    }
    if !move_fouls.is_empty() {
        // 王手中か分からない反則として渡すと、公式 crate は反則した移動の成/不成だけを落とす(A3)。
        let twins: Vec<FoulAttempt> = move_fouls
            .iter()
            .map(|foul| FoulAttempt {
                action: *foul,
                in_check_before: None,
            })
            .collect();
        mark_official(
            &mut rules,
            &base,
            &own,
            setting,
            &ActionHistory {
                consecutive_fouls: &twins,
                last_lost_piece_square: None,
            },
            RULE_A3,
        );
        if !observation.in_check {
            let attempts: Vec<FoulAttempt> = move_fouls
                .iter()
                .map(|foul| FoulAttempt {
                    action: *foul,
                    in_check_before: Some(false),
                })
                .collect();
            let mut extended = vec![0u16; ACTION_COUNT];
            mark_official(
                &mut extended,
                &base,
                &own,
                setting,
                &ActionHistory {
                    consecutive_fouls: &attempts,
                    last_lost_piece_square: None,
                },
                RULE_A4,
            );
            for &action in &base {
                if extended[action] != 0 && rules[action] & RULE_A3 == 0 {
                    rules[action] |= RULE_A4;
                }
            }
        }
    }

    // B1〜B3: 相手の駒がいると確定したマス。
    let mut occupied: Vec<(Square, u16)> = Vec::new();
    if let Some(square) = observation.last_lost_piece_square {
        occupied.push((square, RULE_B1));
    }
    if !observation.in_check {
        for foul in &fouls {
            match *foul {
                // 王手中でないときの打ちの反則は、打ち先に相手の駒がいるか打ち歩詰め(考慮しない)。
                Move::Drop { to, .. } => occupied.push((to, RULE_B2)),
                // 王手中でないときの 2 マスの直線の移動の反則は、間の 1 マスの遮りか、移動元のピン。
                // 移動元がピンされえない(玉の筋で最初の自駒でない、または移動がその筋と平行)なら遮り。
                Move::Normal { from, to, .. } => {
                    let Some(king) = king else { continue };
                    let Some((direction, distance)) = line(from, to) else {
                        continue;
                    };
                    if distance != 2 {
                        continue;
                    }
                    let pinnable = pin_direction(own_squares, king, from, setting)
                        .is_some_and(|pin| pin != direction && pin != (-direction.0, -direction.1));
                    if pinnable {
                        continue;
                    }
                    if let Some(middle) = shift(from, direction, 1, setting) {
                        occupied.push((middle, RULE_B3));
                    }
                }
            }
        }
    }

    let moves: Vec<(usize, Move)> = base
        .iter()
        .filter_map(|&action| action_index_to_move(&own, true, action).map(|mv| (action, mv)))
        .collect();
    for &(action, mv) in &moves {
        for &(square, rule) in &occupied {
            let hit = match mv {
                Move::Normal { from, to, .. } => between(from, to).contains(square),
                // 直前に取られたマスへの打ちは A1、打ちの反則のマスへの打ちは同一反則マスクが落とす。
                Move::Drop { to, .. } => rule == RULE_B3 && to == square,
            };
            if hit {
                rules[action] |= rule;
            }
        }
    }

    // B4〜B6: 王手中に王手を解消しえない手。
    if observation.in_check
        && let Some(king) = king
    {
        let context = CheckContext::new(&own, setting, king);
        let captured = observation.last_lost_piece_square;
        let kinds = if captured.is_some() {
            context.opponent_kinds(observation.piece_totals)
        } else {
            Vec::new()
        };
        let shape = context.hypotheses(captured, HypothesisFilter::Shape, &kinds);
        let blocks = context.hypotheses(captured, HypothesisFilter::OwnBlocks, &kinds);
        let final_hypotheses =
            context.hypotheses(captured, HypothesisFilter::OpponentKinds, &kinds);
        for &(action, mv) in &moves {
            if !context.rules_out(mv, &final_hypotheses) {
                continue;
            }
            rules[action] |= if context.rules_out(mv, &shape) {
                RULE_B4
            } else if context.rules_out(mv, &blocks) {
                RULE_B5
            } else {
                RULE_B6
            };
        }
    }

    base.into_iter()
        .filter(|action| rules[*action] != 0)
        .map(|action| (action, rules[action]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_legality_extended::GameKind;
    use shogi_usi_parser::FromUsi;
    use tsuitate_game::{Game, Info};

    fn setting() -> Setting {
        Setting::new(9, 9, 3, GameKind::Shogi, true)
    }

    /// 局面・手・マスを先手番のまま読むか、盤を 180 度回して先後を入れ替えて(後手番で)読むか。
    #[derive(Clone, Copy, Debug)]
    struct View {
        rotated: bool,
    }

    const VIEWS: [View; 2] = [View { rotated: false }, View { rotated: true }];

    impl View {
        fn turn(self, square: Square) -> Square {
            if self.rotated {
                Square::new(10 - square.file(), 10 - square.rank()).unwrap()
            } else {
                square
            }
        }

        fn piece(self, piece: Piece) -> Piece {
            if self.rotated {
                Piece::new(piece.piece_kind(), piece.color().flip())
            } else {
                piece
            }
        }

        /// 先手番で書いた SFEN の盤・持駒・手番。
        fn position(self, sfen: &str) -> PartialPosition {
            let written = PartialPosition::from_usi(&format!("sfen {sfen}")).unwrap();
            if !self.rotated {
                return written;
            }
            let mut position = PartialPosition::empty();
            position.side_to_move_set(written.side_to_move().flip());
            for square in Square::all() {
                if let Some(piece) = written.piece_at(square) {
                    position.piece_set(self.turn(square), Some(self.piece(piece)));
                }
            }
            for color in [Color::Black, Color::White] {
                *position.hand_of_a_player_mut(color.flip()) = written.hand_of_a_player(color);
            }
            position
        }

        /// USI の手(打ちは先手の駒として書く)。
        fn mv(self, usi: &str) -> Move {
            match Move::from_usi(usi).unwrap() {
                Move::Normal { from, to, promote } => Move::Normal {
                    from: self.turn(from),
                    to: self.turn(to),
                    promote,
                },
                Move::Drop { piece, to } => Move::Drop {
                    piece: self.piece(piece),
                    to: self.turn(to),
                },
            }
        }

        /// USI のマス("2e" = 2 筋 5 段)。
        fn square(self, usi: &str) -> Square {
            let bytes = usi.as_bytes();
            self.turn(Square::new(bytes[0] - b'0', bytes[1] - b'a' + 1).unwrap())
        }

        fn dropped(
            self,
            full: &PartialPosition,
            in_check: bool,
            last_lost: Option<&str>,
            fouls: &[&str],
            totals: &PieceTotals,
        ) -> Vec<(Move, u16)> {
            let fouls: Vec<Move> = fouls.iter().map(|usi| self.mv(usi)).collect();
            let observation = FoulMask2Observation {
                in_check,
                last_lost_piece_square: last_lost.map(|usi| self.square(usi)),
                turn_fouls: &fouls,
                piece_totals: totals,
            };
            foul_mask2_actions(full, &setting(), &observation)
                .into_iter()
                .map(|(action, rules)| (action_index_to_move(full, true, action).unwrap(), rules))
                .collect()
        }

        /// `full` を真の局面とする観測でのマスク 2。落とした手が全部、真の局面で反則であることも確かめる。
        fn sound_mask2(
            self,
            full: &PartialPosition,
            in_check: bool,
            last_lost: Option<&str>,
            fouls: &[&str],
            totals: &PieceTotals,
        ) -> Vec<(Move, u16)> {
            let result = self.dropped(full, in_check, last_lost, fouls, totals);
            for (mv, rules) in &result {
                assert!(
                    is_foul(full, in_check, *mv),
                    "{self:?}: {mv:?} (rules {rules:#b}) is legal on the true board"
                );
            }
            result
        }

        fn rules_of(self, dropped: &[(Move, u16)], usi: &str) -> u16 {
            let target = self.mv(usi);
            dropped
                .iter()
                .find(|(candidate, _)| *candidate == target)
                .map_or(0, |(_, rules)| *rules)
        }

        fn is_foul(self, full: &PartialPosition, in_check: bool, usi: &str) -> bool {
            is_foul(full, in_check, self.mv(usi))
        }
    }

    fn standard_totals() -> PieceTotals {
        PieceTotals::from_position(&PartialPosition::startpos())
    }

    /// 真の局面で手番側が `mv` を指すと反則になるか。
    fn is_foul(full: &PartialPosition, in_check: bool, mv: Move) -> bool {
        let mut game = Game::new(
            full.clone(),
            [9, 9],
            150,
            Some(if in_check { Info::Check } else { Info::None }),
        );
        game.make_move(mv, &setting()).expect("visible candidate");
        matches!(game.last_info, Some(Info::Foul | Info::FoulUnderCheck))
    }

    #[test]
    fn hidden_pieces_do_not_change_the_result() {
        // 相手の駒を消した局面でも同じ手を落とす(相手の駒・持駒を読まない)。
        for view in VIEWS {
            let full = view.position("4k4/9/9/9/7p1/9/9/7R1/4K4 b G 1");
            let side = full.side_to_move();
            let mut own = full.clone();
            for square in Square::all() {
                if own
                    .piece_at(square)
                    .is_some_and(|piece| piece.color() != side)
                {
                    own.piece_set(square, None);
                }
            }
            for in_check in [false, true] {
                let totals = standard_totals();
                let from_full = view.dropped(&full, in_check, Some("2e"), &["2h2c"], &totals);
                assert!(!from_full.is_empty());
                assert_eq!(
                    from_full,
                    view.dropped(&own, in_check, Some("2e"), &["2h2c"], &totals)
                );
            }
        }
    }

    #[test]
    fn b1_moves_through_the_last_lost_square() {
        for view in VIEWS {
            // 相手の歩が 2五で自駒を取った直後。2八の飛車は 2五を越えられない。
            let full = view.position("4k4/9/9/9/7p1/9/9/7R1/4K4 b G 1");
            let result = view.sound_mask2(&full, false, Some("2e"), &[], &standard_totals());
            for usi in ["2h2d", "2h2c", "2h2b", "2h2a", "2h2c+", "2h2a+"] {
                assert_eq!(view.rules_of(&result, usi), RULE_B1, "{view:?} {usi}");
            }
            // 取られたマスへの打ちは公式 crate の A1。
            assert_eq!(view.rules_of(&result, "G*2e"), RULE_A1);
            // 取り返す手と手前への移動は残る(合法)。
            for usi in ["2h2e", "2h2f", "2h3h"] {
                assert_eq!(view.rules_of(&result, usi), 0, "{view:?} {usi}");
                assert!(!view.is_foul(&full, false, usi), "{view:?} {usi}");
            }
        }
    }

    #[test]
    fn b2_moves_through_a_drop_foul_square() {
        for view in VIEWS {
            // 2五に相手の銀(見えない)。打ちの反則の後は 2五を越える移動も反則。歩打ちの反則も同じ根拠にする。
            let full = view.position("4k4/9/9/9/7s1/9/9/7R1/4K4 b GP 1");
            for foul in ["G*2e", "P*2e"] {
                let result = view.sound_mask2(&full, false, None, &[foul], &standard_totals());
                for usi in ["2h2d", "2h2a+"] {
                    assert_eq!(
                        view.rules_of(&result, usi),
                        RULE_B2,
                        "{view:?} {foul} {usi}"
                    );
                }
                for usi in ["2h2e", "2h2f"] {
                    assert_eq!(view.rules_of(&result, usi), 0, "{view:?} {foul} {usi}");
                    assert!(!view.is_foul(&full, false, usi), "{view:?} {usi}");
                }
            }
            // 王手中の打ちの反則は合駒にならなかっただけかもしれないので根拠にしない。
            let in_check = view.dropped(&full, true, None, &["G*2e"], &standard_totals());
            assert!(in_check.iter().all(|(_, rules)| rules & RULE_B2 == 0));
        }
    }

    #[test]
    fn b3_middle_square_of_a_two_square_slide_foul() {
        for view in VIEWS {
            // 2七に相手の歩(見えない)。2八飛→2六が反則なら 2七に相手の駒がいる: 2七への打ちと、2七を越える移動を落とす。
            let full = view.position("4k4/9/9/9/9/8B/7p1/7R1/4K4 b G 1");
            let result = view.sound_mask2(&full, false, None, &["2h2f"], &standard_totals());
            assert_eq!(view.rules_of(&result, "G*2g"), RULE_B3);
            // 1六角→3八・4九 は 2七を越える。
            assert_eq!(view.rules_of(&result, "1f3h"), RULE_B3);
            assert_eq!(view.rules_of(&result, "1f4i"), RULE_B3);
            // 2六への打ちと 2七で取る手は残る(合法)。
            for usi in ["G*2f", "1f2g", "2h2g"] {
                assert_eq!(view.rules_of(&result, usi), 0, "{view:?} {usi}");
                assert!(!view.is_foul(&full, false, usi), "{view:?} {usi}");
            }
        }
    }

    #[test]
    fn b3_skips_a_piece_that_may_be_pinned() {
        for view in VIEWS {
            // 5八の飛車は 5九の玉の筋で最初の自駒。横への 2 マスの移動の反則は 5筋の相手の飛車によるピンでもありうる
            // (この局面は 5三に相手の飛車がいて、4八は空いている)。4八への打ちは合法のまま残す。
            let full = view.position("4k4/9/4r4/9/9/9/9/4R4/4K4 b G 1");
            assert!(view.is_foul(&full, false, "5h3h"));
            let result = view.sound_mask2(&full, false, None, &["5h3h"], &standard_totals());
            assert_eq!(view.rules_of(&result, "G*4h"), 0);
            assert!(!view.is_foul(&full, false, "G*4h"));
            // 筋に沿う移動の反則なら原因は遮りだけ(5七に相手の歩)。
            let full = view.position("4k4/9/9/9/9/9/4p4/4R4/4K4 b G 1");
            let result = view.sound_mask2(&full, false, None, &["5h5f"], &standard_totals());
            assert_eq!(view.rules_of(&result, "G*5g"), RULE_B3);
        }
    }

    #[test]
    fn b4_moves_that_cannot_resolve_any_check() {
        for view in VIEWS {
            // 5一の相手の飛車で 5九の玉に王手(駒取りなし)。9七の歩を突く手はどの仮説の王手も解消しない。
            let full = view.position("k3r4/9/9/9/9/9/P8/3G5/4K4 b G 1");
            let result = view.sound_mask2(&full, true, None, &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "9g9f"), RULE_B4);
            // 5筋への合駒と玉の逃げは残る(合法)。
            for usi in ["G*5e", "6h5h", "5i4i"] {
                assert_eq!(view.rules_of(&result, usi), 0, "{view:?} {usi}");
                assert!(!view.is_foul(&full, true, usi), "{view:?} {usi}");
            }
        }
    }

    #[test]
    fn b4_keeps_capturing_a_knight_checker() {
        for view in VIEWS {
            // 4七の相手の桂で 5九の玉に王手(駒取りなし)。桂を取る 4八金→4七 は玉の筋の上に無い手なので、桂の王手の仮説が
            // 無ければ落ちてしまう。関係ない手は落ちる。
            let full = view.position("k8/9/9/9/9/9/P4n3/5G3/4K4 b - 1");
            let result = view.sound_mask2(&full, true, None, &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "4h4g"), 0);
            assert!(!view.is_foul(&full, true, "4h4g"));
            assert_eq!(view.rules_of(&result, "9g9f"), RULE_B4);
        }
    }

    #[test]
    fn b5_capture_check_hypotheses_narrowed_by_own_blocks() {
        for view in VIEWS {
            // 5八の玉。相手の角が 3六で自駒を取って王手。4六の金・4五の銀が、5筋の開き王手の元のマス(5六・5四)から
            // 3六への移動と、7六→3六の移動の途中を遮る。4八の銀で 4八→3六(桂跳びの形)の開き王手も無い。
            let full = view.position("4k4/9/9/9/5S3/5Gb2/P8/4KS3/9 b - 1");
            let result = view.sound_mask2(&full, true, Some("3f"), &[], &standard_totals());
            // 4七玉・6九玉は角の筋の上。自駒の遮りを見ない仮説(B4)では 5筋の飛び駒の仮説が残るので落とせない。
            assert_eq!(view.rules_of(&result, "5h4g"), RULE_B5);
            assert_eq!(view.rules_of(&result, "5h6i"), RULE_B5);
            // 9七の歩を突く手はどの仮説でも解消しない(B4)。
            assert_eq!(view.rules_of(&result, "9g9f"), RULE_B4);
            // 王手駒を取る手・合駒・筋から外れる玉の逃げは残る(合法)。
            for usi in ["4f3f", "4h4g", "5h6g", "5h5g"] {
                assert_eq!(view.rules_of(&result, usi), 0, "{view:?} {usi}");
                assert!(!view.is_foul(&full, true, usi), "{view:?} {usi}");
            }
        }
    }

    #[test]
    fn b5_keeps_an_escape_from_a_real_discovered_check() {
        for view in VIEWS {
            // 相手の飛車が 5六→3六で取り、5三の相手の飛車の開き王手。4六に自駒が無いので 5筋の仮説は残り、
            // 4七玉(合法)は落とさない。
            let full = view.position("k8/9/4r4/9/5S3/6r2/P8/4KS3/9 b - 1");
            assert!(!view.is_foul(&full, true, "5h4g"));
            let result = view.sound_mask2(&full, true, Some("3f"), &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "5h4g"), 0);
        }
    }

    #[test]
    fn b6_capture_check_hypotheses_narrowed_by_opponent_kinds() {
        for view in VIEWS {
            // B5 の局面から 4八の銀を外す。8 段の筋の開き王手は、元のマスが 4八(4八→3六 は桂跳びの形)・3八(縦の 2 マス)・
            // 2八(桂跳びの形)のどれか。相手の桂は手番側の陣へ向かって跳べず、飛車 2 枚が自分の持駒なら 3八→3六 と動ける
            // 相手の駒も無いので、4七玉・6九玉を落とす。
            let board = "k8/9/9/9/5S3/5Gb2/P8/4K4/9";
            let full = view.position(&format!("{board} b 2R 1"));
            let result = view.sound_mask2(&full, true, Some("3f"), &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "5h4g"), RULE_B6);
            assert_eq!(view.rules_of(&result, "5h6i"), RULE_B6);
            assert_eq!(view.rules_of(&result, "R*4g"), 0);
            // 飛車が 1 枚でも相手にありうれば落とさない。
            let full = view.position(&format!("{board} b R 1"));
            let result = view.sound_mask2(&full, true, Some("3f"), &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "5h4g"), 0);
        }
    }

    #[test]
    fn b6_keeps_an_escape_from_a_real_discovered_check() {
        for view in VIEWS {
            // 相手の飛車が 3八→3六で取り、1八の相手の飛車の開き王手。4七玉は合法なので落とさない。
            let full = view.position("k8/9/9/9/5S3/5Gr2/P8/4K3r/9 b - 1");
            assert!(!view.is_foul(&full, true, "5h4g"));
            let result = view.sound_mask2(&full, true, Some("3f"), &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "5h4g"), 0);
        }
    }

    #[test]
    fn official_rules_are_attributed_by_part() {
        for view in VIEWS {
            // A1: 直前に取られたマスへの打ち。
            let full = view.position("4k4/9/9/1p7/9/9/9/7R1/4K4 b GS 1");
            let result = view.sound_mask2(&full, false, Some("8d"), &[], &standard_totals());
            assert_eq!(view.rules_of(&result, "G*8d"), RULE_A1);
            // A2: 打ちの反則のマスへの別の駒の打ち。
            let full = view.position("4k4/9/9/9/7s1/9/9/7R1/4K4 b GS 1");
            let result = view.sound_mask2(&full, false, None, &["G*2e"], &standard_totals());
            assert_eq!(view.rules_of(&result, "S*2e"), RULE_A2);
            // A3: 反則した移動の成/不成の片割れ。A4: 王手中でないときの飛び駒の反則より遠い移動。
            let full = view.position("4k4/9/7p1/9/9/9/9/7R1/4K4 b - 1");
            let result = view.sound_mask2(&full, false, None, &["2h2b"], &standard_totals());
            assert_eq!(view.rules_of(&result, "2h2b+"), RULE_A3);
            assert_eq!(view.rules_of(&result, "2h2a"), RULE_A4);
            assert_eq!(view.rules_of(&result, "2h2a+"), RULE_A4);
            assert_eq!(view.rules_of(&result, "2h2c"), 0);
            // 王手中なら遠い移動は A4 で落とさない。
            let in_check = view.dropped(&full, true, None, &["2h2b"], &standard_totals());
            assert_eq!(view.rules_of(&in_check, "2h2a") & RULE_A4, 0);
            assert_eq!(view.rules_of(&in_check, "2h2b+") & RULE_A3, RULE_A3);
        }
    }

    #[test]
    fn no_inputs_drop_nothing() {
        for view in VIEWS {
            let full =
                view.position("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
            assert!(
                view.dropped(&full, false, None, &[], &standard_totals())
                    .is_empty()
            );
        }
    }

    #[test]
    fn piece_totals_count_both_sides_and_hands() {
        assert_eq!(standard_totals().0, [18, 4, 4, 4, 4, 2, 2]);
        let promoted = PartialPosition::from_usi("sfen 4k4/9/9/9/9/9/9/7+R1/4K4 b R 1").unwrap();
        assert_eq!(
            PieceTotals::from_position(&promoted).0,
            [0, 0, 0, 0, 0, 0, 2]
        );
    }
}
