//! Primitivas matemáticas compartidas en `astroloom_rs`:
//! - Medianas O(N) in-place (`median_f32`, `median_f64`)
//! - Reflejos de borde OpenCV (`reflect_101` / `BORDER_REFLECT_101` y `reflect_border` / `BORDER_REFLECT`)
//! - Interpolación Hermite (`smoothstep_f32`) con convención GLSL/WGSL `(edge0, edge1, x)`

/// Mediana O(N) in-place sobre un slice mutable `f32`. Devuelve `0.0` si está vacío.
#[inline(always)]
pub fn median_f32(data: &mut [f32]) -> f32 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    data.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        data[mid]
    } else {
        let val1 = data[mid];
        let val0 = *data[..mid]
            .iter()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(&val1);
        0.5 * (val0 + val1)
    }
}

/// Mediana O(N) in-place sobre un slice mutable `f64`. Devuelve `0.0` si está vacío.
#[inline(always)]
pub fn median_f64(data: &mut [f64]) -> f64 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    data.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        data[mid]
    } else {
        let val1 = data[mid];
        let val0 = *data[..mid]
            .iter()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(&val1);
        0.5 * (val0 + val1)
    }
}

/// Mapeo de coordenadas con reflejo simétrico sin repetir borde (`BORDER_REFLECT_101`: `dcb|abc`).
#[inline(always)]
pub fn reflect_101(pos: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let m = (len - 1) as isize;
    let mut v = pos.abs();
    let cycle = 2 * m;
    v %= cycle;
    if v > m {
        v = cycle - v;
    }
    v as usize
}

/// Mapeo de coordenadas con reflejo de borde repitiendo el extremo (`BORDER_REFLECT`: `cba|abc`).
#[inline(always)]
pub fn reflect_border(pos: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let m = len as isize;
    let cycle = 2 * m;
    let r = pos.rem_euclid(cycle);
    if r >= m {
        (cycle - 1 - r) as usize
    } else {
        r as usize
    }
}

/// Interpolación Hermite suave en `[0, 1]` con orden canónico GLSL/WGSL `(edge0, edge1, x)`.
#[inline(always)]
pub fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_handles_empty_odd_and_even() {
        let mut empty: [f32; 0] = [];
        assert_eq!(median_f32(&mut empty), 0.0);

        let mut odd = [9.0f32, 1.0, 5.0, 3.0, 7.0];
        assert_eq!(median_f32(&mut odd), 5.0);

        let mut even = [4.0f64, 1.0, 3.0, 2.0];
        assert_eq!(median_f64(&mut even), 2.5);
    }

    #[test]
    fn reflect_101_and_reflect_border_match_opencv_semantics() {
        // len = 4 -> indices [0, 1, 2, 3]
        // BORDER_REFLECT_101: -2->2, -1->1, 0->0, 3->3, 4->2, 5->1
        assert_eq!(reflect_101(-2, 4), 2);
        assert_eq!(reflect_101(-1, 4), 1);
        assert_eq!(reflect_101(0, 4), 0);
        assert_eq!(reflect_101(3, 4), 3);
        assert_eq!(reflect_101(4, 4), 2);
        assert_eq!(reflect_101(5, 4), 1);
        assert_eq!(reflect_101(-5, 1), 0);

        // BORDER_REFLECT: -2->1, -1->0, 0->0, 3->3, 4->3, 5->2
        assert_eq!(reflect_border(-2, 4), 1);
        assert_eq!(reflect_border(-1, 4), 0);
        assert_eq!(reflect_border(0, 4), 0);
        assert_eq!(reflect_border(3, 4), 3);
        assert_eq!(reflect_border(4, 4), 3);
        assert_eq!(reflect_border(5, 4), 2);
        assert_eq!(reflect_border(-5, 1), 0);
    }

    #[test]
    fn smoothstep_canonical_order_and_clamping() {
        assert_eq!(smoothstep_f32(2.0, 4.0, 1.0), 0.0);
        assert_eq!(smoothstep_f32(2.0, 4.0, 2.0), 0.0);
        assert!((smoothstep_f32(2.0, 4.0, 3.0) - 0.5).abs() < 1e-6);
        assert_eq!(smoothstep_f32(2.0, 4.0, 4.0), 1.0);
        assert_eq!(smoothstep_f32(2.0, 4.0, 6.0), 1.0);
    }
}
