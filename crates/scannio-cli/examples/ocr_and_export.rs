//! OCR parallelo in italiano su tutto il progetto, esportazione in Markdown
//! e creazione del PDF compresso (300 DPI, JPEG q72) con livello testo cercabile.
//!
//! Uso:
//! `cargo run --release -p scannio-cli --example ocr_and_export -- <dir_progetto> <out_md> <out_pdf>`

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;
use scannio_export::{encode_jpeg, write_pdf_jpeg, JpegPage, PdfOptions, TextWord};
use scannio_ocr::OcrConfig;
use scannio_scan::project::{load_jpeg, Project};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().map(String::as_str).unwrap_or("scansioni/progetto"));
    let out_md = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or(r"C:\Users\BADINO\Documents\scannio\Documento 1.md"),
    );
    let out_pdf = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or(r"C:\Users\BADINO\Documents\scannio\Documento 1_compresso_ocr.pdf"),
    );

    let t0 = Instant::now();
    let proj = Project::open_or_create(&dir)?;
    let doc = proj.documents.first().expect("nessun documento");
    let total = doc.pages.len();
    let dpi = proj.dpi;
    let ocr_cfg = OcrConfig {
        language: "ita".into(),
        ..Default::default()
    };
    if !scannio_ocr::is_available(&ocr_cfg) {
        anyhow::bail!("Tesseract OCR non disponibile");
    }

    println!("Avvio OCR italiano + compressione q72 su {total} pagine...");
    let done = AtomicUsize::new(0);
    let scale_pt = 72.0 / dpi.max(1.0);

    let results: Vec<(usize, JpegPage, String, usize, f32)> = doc
        .pages
        .par_iter()
        .enumerate()
        .map(|(idx, p)| {
            let path = dir.join(&p.rendered);
            let img = load_jpeg(&path).expect("caricamento pagina JPEG");
            let (w, h) = (img.w, img.h);
            // Ricompressione JPEG q72 a piena risoluzione 300 DPI.
            let jpeg = encode_jpeg(&img, 72).expect("codifica JPEG q72");

            // OCR italiano completo della pagina.
            let (text, words, avg_conf) = match scannio_ocr::recognize(&img, &ocr_cfg) {
                Ok(r) => {
                    let n_w = r.words.len();
                    let avg = if n_w > 0 {
                        r.words.iter().map(|w| w.confidence).sum::<f32>() / n_w as f32
                    } else {
                        0.0
                    };
                    let tw: Vec<TextWord> = r
                        .words
                        .into_iter()
                        .map(|w| TextWord {
                            text: w.text,
                            x: w.x * scale_pt,
                            y: w.y * scale_pt,
                            size: (w.height * scale_pt).clamp(4.0, 72.0),
                        })
                        .collect();
                    (r.text, tw, avg)
                }
                Err(e) => {
                    eprintln!("OCR errore pag. {}: {e:#}", idx + 1);
                    (String::new(), Vec::new(), 0.0)
                }
            };

            let n_words = words.len();
            let page = JpegPage {
                jpeg,
                width: w,
                height: h,
                dpi,
                text: words,
            };

            let c = done.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 50 == 0 || c == total {
                println!("  progresso: {c}/{total} ({:.1} s)", t0.elapsed().as_secs_f32());
            }
            (idx, page, text, n_words, avg_conf)
        })
        .collect();

    // Ordina per indice di pagina.
    let mut results = results;
    results.sort_by_key(|r| r.0);

    // 1. Esporta Markdown pulito.
    let mut md = String::with_capacity(1024 * 1024);
    md.push_str("# Documento 1 — OCR completo\n\n");
    let mut total_words = 0usize;
    let mut pages_with_text = 0usize;
    let mut conf_sum = 0.0f32;
    let mut pdf_pages = Vec::with_capacity(total);

    for (idx, jp, text, nw, conf) in results {
        pdf_pages.push(jp);
        total_words += nw;
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            pages_with_text += 1;
            conf_sum += conf;
            md.push_str(&format!("## Pagina {}\n\n{}\n\n---\n\n", idx + 1, trimmed));
        } else {
            md.push_str(&format!("## Pagina {}\n\n*(pagina bianca o non testuale)*\n\n---\n\n", idx + 1));
        }
    }
    std::fs::write(&out_md, &md)?;

    // 2. Scrive PDF compresso con livello testo cercabile.
    let opts = PdfOptions {
        title: "Documento 1".into(),
        ..Default::default()
    };
    write_pdf_jpeg(&out_pdf, &pdf_pages, &opts)?;

    let md_kb = std::fs::metadata(&out_md)?.len() as f64 / 1024.0;
    let pdf_mb = std::fs::metadata(&out_pdf)?.len() as f64 / (1024.0 * 1024.0);
    let mean_conf = if pages_with_text > 0 {
        conf_sum / pages_with_text as f32
    } else {
        0.0
    };
    println!(
        "\nCompletato in {:.1} s!\n  Pagine con testo: {pages_with_text}/{total}\n  Parole riconosciute: {total_words} (confidenza media: {mean_conf:.1}%)\n  Markdown: {} ({md_kb:.1} KB)\n  PDF cercabile: {} ({pdf_mb:.2} MB)",
        t0.elapsed().as_secs_f32(),
        out_md.display(),
        out_pdf.display(),
    );
    Ok(())
}
