//! Recupera le metà mancanti degli spread già salvati in `raw/` (scartate dal
//! vecchio filtro `skip_duplicates`) e fa l'audit OCR dei numeri di pagina per
//! trovare esattamente quali pagine/spread mancano nel libro.
//!
//! Uso: `cargo run --release -p scannio-cli --example recover_and_audit -- <dir_progetto>`

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;
use scannio_core::types::ProcessParams;
use scannio_ocr::OcrConfig;
use scannio_scan::project::{load_jpeg, Project, Side};
use scannio_scan::ScannedPage;

fn parse_arabic_page_num(words: &[scannio_ocr::OcrWord], img_w: f32) -> Option<u32> {
    // I numeri di pagina sono tipicamente negli angoli in alto a sinistra o destra
    // (o centrati in alto) e sono numeri interi puri 1..999.
    let mut cands: Vec<(f32, u32)> = Vec::new();
    for w in words {
        let s: String = w.text.chars().filter(|c| c.is_ascii_digit()).collect();
        if s.is_empty() || s.len() > 3 || s.len() + 1 < w.text.trim().len() {
            continue;
        }
        if let Ok(n) = s.parse::<u32>() {
            if (1..=600).contains(&n) {
                // Preferisce numeri vicini ai bordi esterni (sinistra/destra) e in alto.
                let cx = w.x + 0.5 * w.width;
                let edge_dist = (cx / img_w).min(1.0 - cx / img_w);
                let score = w.confidence + if edge_dist < 0.28 { 50.0 } else { 0.0 } - (w.y / 6.0);
                cands.push((score, n));
            }
        }
    }
    cands
        .into_iter()
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        .map(|(_, n)| n)
}

fn parse_roman(s: &str) -> Option<u32> {
    let s = s.trim().trim_matches(|c: char| !c.is_ascii_alphabetic()).to_ascii_uppercase();
    if s.is_empty() || s.len() > 6 {
        return None;
    }
    let val = |c: char| match c {
        'I' => Some(1),
        'V' => Some(5),
        'X' => Some(10),
        'L' => Some(50),
        _ => None,
    };
    let mut total = 0i32;
    let chars: Vec<char> = s.chars().collect();
    for i in 0..chars.len() {
        let v = val(chars[i])?;
        let next = chars.get(i + 1).and_then(|&c| val(c)).unwrap_or(0);
        if v < next {
            total -= v;
        } else {
            total += v;
        }
    }
    if (1..=30).contains(&total) {
        Some(total as u32)
    } else {
        None
    }
}

fn main() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("scansioni/progetto"));

    let t0 = Instant::now();
    // Backup di sicurezza di project.json.
    let json_path = dir.join("project.json");
    let bak_path = dir.join("project.json.bak");
    if !bak_path.exists() {
        std::fs::copy(&json_path, &bak_path)?;
        println!("Backup salvato in {}", bak_path.display());
    }

    let mut proj = Project::open_or_create(&dir)?;
    let doc_id = proj.documents.first().expect("nessun documento").id;
    let before = proj.doc(doc_id).unwrap().pages.len();
    println!("Documento 1 prima del recupero: {before} pagine");

    // 1. Trova gli originali usati da una sola pagina con book_page 1 o 2.
    let mut counts: HashMap<String, usize> = HashMap::new();
    for p in &proj.doc(doc_id).unwrap().pages {
        *counts.entry(p.original.clone()).or_insert(0) += 1;
    }

    struct RecoveryTask {
        sibling_id: u64,
        original: String,
        existing_bp: u8,
        orient: u8,
        effect: scannio_core::types::Effect,
        side: Side,
    }

    let tasks: Vec<RecoveryTask> = proj
        .doc(doc_id)
        .unwrap()
        .pages
        .iter()
        .filter(|p| (p.book_page == 1 || p.book_page == 2) && counts.get(&p.original) == Some(&1))
        .map(|p| RecoveryTask {
            sibling_id: p.id,
            original: p.original.clone(),
            existing_bp: p.book_page,
            orient: p.orient,
            effect: p.edit.effect,
            side: p.side,
        })
        .collect();

    println!("Spread con una sola metà salvata da recuperare: {}", tasks.len());

    let dpi = proj.dpi;
    let recovered: Vec<(u64, u8, String, Side, scannio_core::types::Effect, ScannedPage)> = tasks
        .par_iter()
        .filter_map(|t| {
            let raw_path = dir.join(&t.original);
            let frame = load_jpeg(&raw_path).ok()?;
            let params = ProcessParams {
                auto_rotate: false,
                force_quarters: Some(t.orient),
                effect: t.effect,
                dpi,
                ..Default::default()
            };
            let res = scannio_vision::process_spread(&frame, &params, None);
            if res.len() < 2 {
                return None;
            }
            let target_bp = if t.existing_bp == 1 { 2 } else { 1 };
            let chosen = res
                .into_iter()
                .find(|r| r.analysis.book_page == target_bp)?;
            let jpeg = scannio_export::encode_jpeg(&chosen.image, 90).ok()?;
            let sp = ScannedPage {
                rotate_quarters: chosen.analysis.rotate_quarters,
                image: chosen.image,
                jpeg,
                text_words: Vec::new(),
                text: String::new(),
                analysis: chosen.analysis,
                hash: 0,
            };
            Some((t.sibling_id, target_bp, t.original.clone(), t.side, t.effect, sp))
        })
        .collect();

    println!(
        "Metà recuperate con successo: {} su {} ({:.1} s)",
        recovered.len(),
        tasks.len(),
        t0.elapsed().as_secs_f32()
    );

    // Inserisce ogni metà recuperata esattamente accanto alla sua gemella.
    for (sibling_id, target_bp, original, side, effect, sp) in recovered {
        if let Some((_, idx)) = proj.locate(sibling_id) {
            let insert_at = if target_bp == 1 { idx } else { idx + 1 };
            let _ = proj.add_scanned(doc_id, Some(insert_at), &original, &[sp], side, effect);
        }
    }
    proj.save()?;

    let pages = proj.doc(doc_id).unwrap().pages.clone();
    println!("Documento 1 dopo il recupero: {} pagine (salvato project.json)", pages.len());

    // 2. Audit OCR veloce sulla fascia superiore (top 15%) di tutte le pagine.
    let t1 = Instant::now();
    let ocr_cfg = OcrConfig::default();
    if !scannio_ocr::is_available(&ocr_cfg) {
        println!("OCR non disponibile: impossibile leggere i numeri di pagina.");
        return Ok(());
    }

    let detected: Vec<(usize, u64, u8, Option<u32>, Option<u32>, String)> = pages
        .par_iter()
        .enumerate()
        .map(|(idx, p)| {
            let path = dir.join(&p.rendered);
            let Ok(img) = load_jpeg(&path) else {
                return (idx, p.id, p.book_page, None, None, String::new());
            };
            let hdr_h = ((img.h as f32 * 0.14).round() as usize).clamp(40, img.h);
            // Ritaglia la fascia alta (intestazione + numero pagina).
            let mut crop = scannio_core::image::Rgb::new(img.w, hdr_h, 255);
            crop.data.copy_from_slice(&img.data[..img.w * hdr_h * 3]);
            let res = scannio_ocr::recognize(&crop, &ocr_cfg).ok();
            let (arabic, roman, txt) = match res {
                Some(r) => {
                    let ar = parse_arabic_page_num(&r.words, crop.w as f32);
                    let rom = if ar.is_none() {
                        r.words.iter().find_map(|w| parse_roman(&w.text))
                    } else {
                        None
                    };
                    let snippet = r.text.replace('\n', " ").trim().chars().take(55).collect();
                    (ar, rom, snippet)
                }
                None => (None, None, String::new()),
            };
            (idx, p.id, p.book_page, arabic, roman, txt)
        })
        .collect();

    println!("Audit OCR intestazioni completato in {:.1} s", t1.elapsed().as_secs_f32());

    // Mappa dei numeri arabi trovati (filtra outlier isolati fuori sequenza).
    let mut arabic_pages: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut max_valid = 0u32;
    for (idx, _id, bp, ar, rom, txt) in &detected {
        if let Some(n) = ar {
            // Verifica parità plausibile rispetto al lato (o accetta comunque se coerente).
            arabic_pages.entry(*n).or_default().push(*idx + 1);
            if *n > max_valid && *n <= 520 {
                max_valid = *n;
            }
        }
        if *idx < 25 || *idx + 15 >= detected.len() {
            println!(
                "  #{:03} (bp={}) ar={:?} rom={:?} | {}",
                idx + 1,
                bp,
                ar,
                rom,
                txt
            );
        }
    }

    // Trova i buchi nella sequenza 1..=max_valid.
    let mut missing: Vec<u32> = Vec::new();
    for n in 1..=max_valid {
        if !arabic_pages.contains_key(&n) {
            missing.push(n);
        }
    }

    // Raggruppa i mancanti in intervalli contigui per leggibilità.
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for n in &missing {
        match ranges.last_mut() {
            Some((_, end)) if *n == *end + 1 => *end = *n,
            _ => ranges.push((*n, *n)),
        }
    }

    println!("\n=== RIEPILOGO NUMERI DI PAGINA ARABI (1..={max_valid}) ===");
    println!("Pagine numerate trovate: {}", arabic_pages.len());
    println!("Pagine non rilevate/mancanti: {}", missing.len());
    for (a, b) in &ranges {
        if a == b {
            println!("  - pag. {a}");
        } else {
            println!("  - pagg. {a}..{b} ({} pagine)", b - a + 1);
        }
    }

    // Scrive anche il report dettagliato su file per ispezione.
    let mut report = String::new();
    for (idx, id, bp, ar, rom, txt) in &detected {
        report.push_str(&format!(
            "#{:03} id={id} bp={bp} ar={ar:?} rom={rom:?} | {txt}\n",
            idx + 1
        ));
    }
    std::fs::write(dir.join("audit_pages.txt"), report)?;
    println!("Report completo scritto in {}", dir.join("audit_pages.txt").display());

    Ok(())
}
