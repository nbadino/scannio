//! Valutazione visiva e timing del rilevatore spread a due pagine.
//! Uso: `cargo run -p scannio-cli --example eval_spread -- <input.png> <output.png>`

use std::time::Instant;

use scannio_core::geom::P;
use scannio_core::image::{Gray, Rgb};
use scannio_vision::{detect_spread_detailed, refine_spread, DetectConfig};

fn draw_line(img: &mut image::RgbImage, a: P, b: P, color: [u8; 3], thickness: i32) {
    let steps = a.dist(b).ceil().max(1.0) as i32;
    let (w, h) = (img.width() as i32, img.height() as i32);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (a.x + (b.x - a.x) * t).round() as i32;
        let y = (a.y + (b.y - a.y) * t).round() as i32;
        for dy in -thickness..=thickness {
            for dx in -thickness..=thickness {
                let (px, py) = (x + dx, y + dy);
                if px >= 0 && py >= 0 && px < w && py < h {
                    img.put_pixel(px as u32, py as u32, image::Rgb(color));
                }
            }
        }
    }
}

fn draw_dot(img: &mut image::RgbImage, c: P, r: i32, fill: [u8; 3], border: [u8; 3]) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (cx, cy) = (c.x.round() as i32, c.y.round() as i32);
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = dx * dx + dy * dy;
            if d2 <= r * r {
                let (px, py) = (cx + dx, cy + dy);
                if px >= 0 && py >= 0 && px < w && py < h {
                    let col = if d2 >= (r - 2) * (r - 2) { border } else { fill };
                    img.put_pixel(px as u32, py as u32, image::Rgb(col));
                }
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        anyhow::bail!("uso: eval_spread <input> <output.png>");
    }
    let mut rgb_img = image::open(&args[0])?.to_rgb8();
    let (w, h) = (rgb_img.width() as usize, rgb_img.height() as usize);
    let gray = Gray::from_rgb(&Rgb::from_vec(w, h, rgb_img.clone().into_raw()));

    let cfg = DetectConfig::default();
    let t0 = Instant::now();
    let Some(det) = detect_spread_detailed(&gray, &cfg) else {
        println!("{}: NESSUNO SPREAD RILEVATO ({:.1} ms)", args[0], t0.elapsed().as_secs_f32() * 1000.0);
        return Ok(());
    };
    let dt_det = t0.elapsed().as_secs_f32() * 1000.0;

    let t1 = Instant::now();
    let det = refine_spread(&gray, &det, 1600);
    let dt_ref = t1.elapsed().as_secs_f32() * 1000.0;

    println!(
        "{} ({w}x{h}): conf={:.3} det={dt_det:.1}ms ref={dt_ref:.1}ms\n  SX: {:?}\n  DX: {:?}",
        args[0],
        det.confidence,
        det.left.quad.corners(),
        det.right.quad.corners(),
    );

    let blue = [64, 156, 255];
    let orange = [255, 175, 40];
    let white = [255, 255, 255];
    let th = ((w.max(h) as f32 / 550.0).round() as i32).clamp(1, 3);

    for page in [&det.left, &det.right] {
        let c = &page.contour;
        for i in 0..c.len() {
            draw_line(&mut rgb_img, c[i], c[(i + 1) % c.len()], blue, th);
        }
    }
    for seg in det.spine.windows(2) {
        draw_line(&mut rgb_img, seg[0], seg[1], orange, th);
    }
    for (idx, p) in [
        det.left.quad.tl,
        det.left.quad.tr,
        det.right.quad.tr,
        det.right.quad.br,
        det.left.quad.br,
        det.left.quad.bl,
    ]
    .iter()
    .enumerate()
    {
        draw_dot(&mut rgb_img, *p, th * 3 + 2, white, if idx == 1 || idx == 4 { orange } else { blue });
    }

    rgb_img.save(&args[1])?;
    Ok(())
}
