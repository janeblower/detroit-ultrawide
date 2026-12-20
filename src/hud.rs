//! Per-piece HUD offset correction.
//!
//! Same approach as the HUD layout fix in DGI (decoded-brain, MIT): the game lays a piece out
//! with the widened UI half extent `k`; we work out where the vanilla 16:9 layout (half extent
//! 0.5) would put it and shift the piece's own offset by the difference, so anchored pieces
//! end up inside a centred 16:9 area instead of being pushed past the screen edge.

pub const VANILLA_ASPECT: f32 = 16.0 / 9.0;
pub const VANILLA_HALF_EXTENT: f32 = 0.5;

/// UI half extent that makes a 16:9 layout fit a screen of the given aspect.
pub fn ui_half_extent(aspect: f32) -> f32 {
    if aspect > VANILLA_ASPECT {
        VANILLA_HALF_EXTENT * aspect / VANILLA_ASPECT
    } else {
        VANILLA_HALF_EXTENT
    }
}

const CENTER: u8 = 4;

pub struct Piece {
    pub pivot: (f32, f32),
    pub size: (f32, f32),
    /// Layer rect `(x0, x1, y1)`.
    pub rect: (f32, f32, f32),
    /// 3x3 anchor grid, column = anchor % 3, row = anchor / 3.
    pub anchor: u8,
    pub offset_y: f32,
}

/// Returns the `(dx, dy)` to add to the piece offset, or `None` when the piece can't be fixed.
pub fn correction(piece: &Piece, k: f32, aspect: f32) -> Option<(f32, f32)> {
    let Piece {
        pivot: (px, py),
        size: (w, h),
        rect: (x0, x1, y1),
        anchor,
        offset_y,
    } = *piece;
    // Centre-anchored pieces are the in-world interaction markers, which the game already places
    // over their object on the real screen; moving them makes the player aim above the object.
    if anchor == CENTER || anchor > 8 || w <= 0.0 || h <= 0.0 || k <= 0.0 || aspect <= 0.0 {
        return None;
    }
    let has_rect = x1 - x0 != 0.0;
    // Without a rect the game itself uses aspect 1 (see the layout function at 0x140bc1ec6).
    let aspect = if has_rect { aspect } else { 1.0 };
    let vanilla_aspect = if has_rect { VANILLA_ASPECT } else { 1.0 };
    let (col, row) = (anchor % 3, anchor / 3);

    let place = |half: f32, aspect: f32| {
        let ax = if has_rect { half * x1 } else { half * w } * px;
        let ay = if has_rect { half * y1 } else { half * h } * py;
        let edge_x = match col {
            0 => ax - half * w,
            2 => half * w - ax,
            _ => 0.0,
        };
        let edge_y = match row {
            0 => ay - half * h / aspect,
            2 => half * h / aspect - ay,
            _ => 0.0,
        };
        let x = half * w * (1.0 - px) + edge_x;
        let y = half * h * (1.0 - py) + edge_y - offset_y * h / aspect;
        (x, y)
    };

    let (cur_x, cur_y) = place(k, aspect);
    let (ref_x, ref_y) = place(VANILLA_HALF_EXTENT, vanilla_aspect);
    let dx = (ref_x - cur_x) / w;
    let dy = (cur_y - ref_y) * aspect / h;
    (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(anchor: u8) -> Piece {
        Piece {
            pivot: (0.9, 0.85),
            size: (1920.0, 1080.0),
            rect: (0.0, 1920.0, 1080.0),
            anchor,
            offset_y: 0.02,
        }
    }

    #[test]
    fn vanilla_screen_needs_no_correction() {
        for anchor in (0..=8).filter(|&a| a != CENTER) {
            let (dx, dy) = correction(&piece(anchor), 0.5, VANILLA_ASPECT).unwrap();
            assert!(
                dx.abs() < 1e-6 && dy.abs() < 1e-6,
                "anchor {anchor}: {dx} {dy}"
            );
        }
    }

    #[test]
    fn ultrawide_moves_corner_pieces() {
        let aspect = 3440.0 / 1440.0;
        let (dx, dy) = correction(&piece(8), ui_half_extent(aspect), aspect).unwrap();
        assert!(dx != 0.0 && dy != 0.0);
    }

    #[test]
    fn leaves_centre_anchored_markers_alone() {
        let aspect = 3440.0 / 1440.0;
        assert!(correction(&piece(CENTER), ui_half_extent(aspect), aspect).is_none());
    }

    #[test]
    fn rejects_bad_input() {
        assert!(correction(&piece(9), 0.6, 2.4).is_none());
        let mut p = piece(0);
        p.size = (0.0, 1080.0);
        assert!(correction(&p, 0.6, 2.4).is_none());
    }

    #[test]
    fn half_extent_matches_known_values() {
        assert_eq!(ui_half_extent(VANILLA_ASPECT), 0.5);
        assert!((ui_half_extent(3440.0 / 1440.0) - 0.671875).abs() < 1e-6);
        assert_eq!(ui_half_extent(4.0 / 3.0), 0.5);
    }
}
