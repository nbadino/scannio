//! Vista Scansione: anteprima live grande, guida allo scatto, ultime pagine.

use std::time::Duration;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Stroke, Vec2};
use scannio_core::types::Effect;

use crate::theme::*;
use crate::workers::{Guide, Mode, Speed, THUMB};
use crate::{App, CamState, View};

pub fn show(app: &mut App, ctx: &egui::Context) {
    side_panel(app, ctx);
    strip(app, ctx);
    egui::CentralPanel::default()
        .frame(egui::Frame::default().fill(BG).inner_margin(egui::Margin::same(S4)))
        .show(ctx, |ui| preview(app, ui));
}

fn side_panel(app: &mut App, ctx: &egui::Context) {
    egui::SidePanel::right("scan-side")
        .exact_width(300.0)
        .resizable(false)
        .frame(egui::Frame::default().fill(SURFACE).inner_margin(egui::Margin::same(S4)))
        .show(ctx, |ui| {
            let w = ui.available_width();
            section(ui, "Modalità");
            if segmented(ui, &mut app.mode, &[(Mode::Sheets, "Fogli"), (Mode::Book, "Libro"), (Mode::Duplex, "Fronte/retro")], w) {
                app.ctl().mode = app.mode;
            }
            ui.label(
                RichText::new(match app.mode {
                    Mode::Sheets => "Un foglio per scatto. Cambia foglio e tieni fermo.",
                    Mode::Book => "Libro aperto: due pagine per scatto. Gira pagina e tieni fermo.",
                    Mode::Duplex => "Scatta il fronte, gira il foglio, scatta il retro.",
                })
                .small()
                .color(MUTED),
            );

            section(ui, "Scatto");
            if toggle(ui, &mut app.auto, "Scatto automatico") {
                app.ctl().auto = app.auto;
            }
            ui.add_enabled_ui(app.auto, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Velocità").color(MUTED));
                });
                if segmented(ui, &mut app.speed, &[(Speed::Slow, "Calma"), (Speed::Normal, "Normale"), (Speed::Fast, "Rapida")], w) {
                    app.ctl().speed = app.speed;
                }
            });
            ui.add_space(S1);
            if toggle(ui, &mut app.lamp, "Lampada") {
                app.ctl().lamp = app.lamp;
            }

            section(ui, "Elaborazione");
            if segmented(ui, &mut app.effect, &[(Effect::Color, "Colore"), (Effect::Grayscale, "Grigi"), (Effect::BlackAndWhite, "B/N"), (Effect::Photo, "Foto")], w) {
                app.ctl().effect = app.effect;
            }

            section(ui, "Documento");
            let docs: Vec<(u64, String, usize)> = app.project.documents.iter().map(|d| (d.id, d.name.clone(), d.pages.len())).collect();
            let current = docs.iter().find(|d| d.0 == app.scan_doc).map(|d| format!("{}  ·  {} pag.", d.1, d.2)).unwrap_or_default();
            let mut chosen = app.scan_doc;
            egui::ComboBox::from_id_salt("scan-doc").width(w).selected_text(current).show_ui(ui, |ui| {
                for (id, name, n) in &docs {
                    ui.selectable_value(&mut chosen, *id, format!("{name}  ·  {n} pag."));
                }
            });
            if chosen != app.scan_doc {
                app.set_scan_doc(chosen);
            }
            if button(ui, "+ Nuovo documento").clicked() {
                app.new_scan_document();
            }

            if !app.demo {
                section(ui, "Camera");
                let mut chosen = app.device_index;
                egui::ComboBox::from_id_salt("device")
                    .width(w)
                    .selected_text(app.devices.get(app.device_index).cloned().unwrap_or_else(|| "nessuna camera".into()))
                    .show_ui(ui, |ui| {
                        for (i, name) in app.devices.iter().enumerate() {
                            ui.selectable_value(&mut chosen, i, name);
                        }
                    });
                if chosen != app.device_index {
                    app.device_index = chosen;
                    let dev = app.devices.get(chosen).cloned();
                    let mut c = app.ctl();
                    c.device = dev;
                    c.restart = true;
                }
            }

            // Pulsante di scatto in fondo al pannello.
            ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                ui.horizontal(|ui| {
                    kbd(ui, "Spazio");
                    ui.label(RichText::new("scatta  ·").small().color(MUTED));
                    kbd(ui, "Esc");
                    ui.label(RichText::new("annulla riscatto").small().color(MUTED));
                });
                ui.add_space(S2);
                let btn = egui::Button::new(RichText::new("Scatta").size(17.0).strong().color(ON_ACCENT)).fill(ACCENT).rounding(12.0).min_size(Vec2::new(w, 52.0));
                if ui.add(btn).clicked() {
                    app.shoot();
                }
            });
        });
}

/// Striscia con le ultime pagine del documento di destinazione.
fn strip(app: &mut App, ctx: &egui::Context) {
    egui::TopBottomPanel::bottom("strip")
        .exact_height(172.0)
        .frame(egui::Frame::default().fill(SURFACE).inner_margin(egui::Margin::symmetric(S4, S3)).stroke(Stroke::new(1.0_f32, LINE)))
        .show(ctx, |ui| {
            let doc = app.project.doc(app.scan_doc).cloned();
            let pending = app.pending();
            ui.horizontal(|ui| {
                let name = doc.as_ref().map(|d| d.name.as_str()).unwrap_or("—");
                ui.label(RichText::new(name).strong());
                let n = doc.as_ref().map_or(0, |d| d.pages.len());
                ui.label(RichText::new(format!("{n} {}", if n == 1 { "pagina" } else { "pagine" })).color(MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if button(ui, "Rivedi tutto").clicked() {
                        app.view = View::Review;
                    }
                });
            });
            ui.add_space(S1);
            let h = ui.available_height();
            egui::ScrollArea::horizontal().stick_to_right(true).auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    let pages = doc.map(|d| d.pages).unwrap_or_default();
                    if pages.is_empty() && pending == 0 {
                        ui.label(RichText::new("Le pagine scattate compaiono qui.").color(MUTED));
                    }
                    let start = pages.len().saturating_sub(30);
                    for (i, p) in pages.iter().enumerate().skip(start) {
                        let tex = app.texture(&p.rendered, THUMB);
                        let w = (h - 20.0) * p.size.0 as f32 / p.size.1.max(1) as f32;
                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w.clamp(60.0, 200.0), h), egui::Sense::click());
                        let img_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width(), h - 20.0));
                        ui.painter().rect_filled(img_rect, 6.0, CARD);
                        if let Some(t) = tex {
                            ui.painter().image(t.id(), fit(img_rect, t.size_vec2()), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                        }
                        if app.busy.contains(&p.id) {
                            spinner(ui.painter(), img_rect.center(), 10.0, ui.input(|i| i.time));
                        }
                        let tag = match (p.side, p.book_page) {
                            (scannio_scan::project::Side::Front, _) => format!("{} · F", i + 1),
                            (scannio_scan::project::Side::Back, _) => format!("{} · R", i + 1),
                            (_, 1) => format!("{} · sx", i + 1),
                            (_, 2) => format!("{} · dx", i + 1),
                            _ => format!("{}", i + 1),
                        };
                        ui.painter().text(Pos2::new(rect.center().x, rect.bottom() - 8.0), Align2::CENTER_CENTER, tag, FontId::proportional(12.0), MUTED);
                        if resp.hovered() {
                            ui.painter().rect_stroke(img_rect, 6.0, Stroke::new(1.5_f32, ACCENT));
                        }
                        if resp.double_clicked() {
                            app.open_editor(p.id);
                        } else if resp.clicked() {
                            app.selected = [p.id].into();
                        }
                    }
                    // Segnaposto per gli scatti in coda.
                    for _ in 0..pending {
                        let (rect, _) = ui.allocate_exact_size(Vec2::new((h - 20.0) * 0.72, h), egui::Sense::hover());
                        let img_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width(), h - 20.0));
                        ui.painter().rect_filled(img_rect, 6.0, CARD);
                        ui.painter().rect_stroke(img_rect, 6.0, Stroke::new(1.0_f32, LINE));
                        spinner(ui.painter(), img_rect.center(), 12.0, ui.input(|i| i.time));
                        ui.painter().text(Pos2::new(rect.center().x, rect.bottom() - 8.0), Align2::CENTER_CENTER, "elaboro…", FontId::proportional(12.0), MUTED);
                        ui.ctx().request_repaint_after(Duration::from_millis(33));
                    }
                });
            });
        });
}

fn preview(app: &mut App, ui: &mut egui::Ui) {
    let rect = ui.available_rect_before_wrap();
    ui.allocate_rect(rect, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, RADIUS + 4.0, SURFACE);

    let Some(tex) = app.live.clone() else {
        match &app.cam {
            CamState::Error(e) => {
                empty_state(&painter, rect, "📷", "Camera non disponibile", "Controlla il cavo USB o scegli un'altra camera");
                let msg: String = e.chars().take(140).collect();
                painter.text(rect.center() + Vec2::new(0.0, 56.0), Align2::CENTER_CENTER, msg, FontId::proportional(12.0), ERR);
                let r = Rect::from_center_size(rect.center() + Vec2::new(0.0, 96.0), Vec2::new(120.0, 32.0));
                if ui.put(r, egui::Button::new("Riprova").fill(CARD)).clicked() {
                    app.ctl().restart = true;
                }
            }
            _ => {
                empty_state(&painter, rect, "⏳", "Avvio della camera…", "La prima apertura richiede qualche secondo");
                spinner(&painter, rect.center() + Vec2::new(0.0, 64.0), 10.0, ui.input(|i| i.time));
                ui.ctx().request_repaint_after(Duration::from_millis(33));
            }
        }
        return;
    };

    let img = fit(rect.shrink(S4), app.live_size);
    painter.image(tex.id(), img, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
    let to_screen = |p: scannio_core::geom::P| Pos2::new(img.left() + p.x / app.live_size.x * img.width(), img.top() + p.y / app.live_size.y * img.height());

    // Verde = acquisita, si può girare; ambra = movimento o mano; blu = attesa.
    let color = match app.guide {
        Guide::Fired | Guide::Turn => OK,
        Guide::Moving | Guide::Hand => WARN,
        _ => ACCENT,
    };
    // Cornice spessa attorno al live: si vede con la coda dell'occhio mentre
    // si guarda il libro.
    if app.guide != Guide::Manual && app.guide != Guide::NoPage {
        painter.rect_stroke(img, 6.0, Stroke::new(8.0_f32, color));
    }
    if let Some(sp) = &app.live_spread {
        // Contorni curvi indipendenti delle due pagine + piega centrale curva.
        for page in [&sp.left, &sp.right] {
            let pts: Vec<Pos2> = page.contour.iter().map(|p| to_screen(*p)).collect();
            if pts.len() >= 3 {
                painter.add(egui::Shape::closed_line(pts, Stroke::new(2.5_f32, color)));
            }
        }
        // Piega centrale curva tratteggiata.
        let spine: Vec<Pos2> = sp.spine.iter().map(|p| to_screen(*p)).collect();
        if spine.len() >= 2 {
            for seg in spine.windows(2) {
                painter.add(egui::Shape::dashed_line(&[seg[0], seg[1]], Stroke::new(2.0_f32, WARN), 8.0, 5.0));
            }
            painter.text(spine[0] + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, "piega", FontId::proportional(12.0), WARN);
        }
        // I 6 vertici principali (4 angoli esterni + 2 estremi piega).
        let corners = [
            sp.left.quad.tl,
            sp.left.quad.tr,
            sp.right.quad.tr,
            sp.right.quad.br,
            sp.left.quad.br,
            sp.left.quad.bl,
        ];
        for (idx, p) in corners.iter().enumerate() {
            let pos = to_screen(*p);
            let stroke_col = if idx == 1 || idx == 4 { WARN } else { color };
            painter.circle_filled(pos, 4.5, Color32::WHITE);
            painter.circle_stroke(pos, 4.5, Stroke::new(2.0_f32, stroke_col));
        }
    } else if let Some(q) = app.live_quad {
        let pts: Vec<Pos2> = q.corners().iter().map(|p| to_screen(*p)).collect();
        // Fuori dal foglio un velo leggero: il foglio risalta.
        painter.add(egui::Shape::convex_polygon(pts.clone(), color.linear_multiply(0.08), Stroke::NONE));
        painter.add(egui::Shape::closed_line(pts.clone(), Stroke::new(2.5_f32, color)));
        for p in &pts {
            painter.circle_filled(*p, 5.0, Color32::WHITE);
            painter.circle_stroke(*p, 5.0, Stroke::new(2.0_f32, color));
        }
        if let Some([a, b]) = app.live_gutter {
            let (a, b) = (to_screen(a), to_screen(b));
            painter.add(egui::Shape::dashed_line(&[a, b], Stroke::new(2.0_f32, WARN), 10.0, 6.0));
            painter.text(a + Vec2::new(0.0, -12.0), Align2::CENTER_BOTTOM, "piega", FontId::proportional(12.0), WARN);
        }
    }

    // Lampo bianco allo scatto.
    if let Some(t) = app.flash {
        let a = 1.0 - t.elapsed().as_secs_f32() / 0.35;
        if a > 0.0 {
            painter.rect_filled(img, 0.0, Color32::from_white_alpha((a * 120.0) as u8));
            ui.ctx().request_repaint();
        }
    }

    // Indicazioni in alto a sinistra.
    let mut chip_x = rect.left() + S4;
    let mut chip = |text: String, c: Color32| {
        let g = painter.layout_no_wrap(text, FontId::proportional(12.0), c);
        let r = Rect::from_min_size(Pos2::new(chip_x, rect.top() + S4), g.size() + Vec2::new(16.0, 10.0));
        painter.rect_filled(r, 8.0, Color32::from_black_alpha(170));
        painter.galley(r.center() - g.size() / 2.0, g, c);
        chip_x = r.right() + S2;
    };
    chip(format!("{:.0} fps", app.fps), MUTED);
    if let Some(id) = app.shared.ctl.lock().unwrap().retake {
        let label = app
            .project
            .locate(id)
            .and_then(|(d, i)| app.project.doc(d).map(|doc| format!("Riscatto: pagina {} di «{}» · Esc annulla", i + 1, doc.name)))
            .unwrap_or_else(|| "Riscatto".into());
        chip(label, WARN);
    }

    // Guida in basso al centro.
    let (text, fg, bg) = match app.guide {
        Guide::Manual => ("In pausa · ▶ Avvia per lo scatto automatico, Spazio per uno scatto".to_string(), TEXT, Color32::from_black_alpha(190)),
        Guide::NoPage => (if app.mode == Mode::Book { "Apri il libro sotto la camera" } else { "Metti un foglio sotto la camera" }.to_string(), TEXT, Color32::from_black_alpha(190)),
        Guide::Moving => ("In movimento…".to_string(), Color32::BLACK, WARN),
        Guide::Hand => ("Togli la mano dalla pagina".to_string(), Color32::BLACK, WARN),
        Guide::Holding(_) => ("Tieni fermo".to_string(), Color32::BLACK, ACCENT),
        Guide::Fired | Guide::Turn => (match app.mode {
            Mode::Book => "✓ Acquisita — gira pagina",
            Mode::Duplex => "✓ Acquisito — gira il foglio",
            Mode::Sheets => "✓ Acquisito — cambia foglio",
        }
        .to_string(), Color32::BLACK, OK),
    };
    let center = Pos2::new(rect.center().x, rect.bottom() - 44.0);
    let pr = pill(&painter, center, &text, fg, bg);

    // Sessione automatica: avvia / pausa / termina, in alto a destra.
    let bw = Vec2::new(150.0, 40.0);
    let r1 = Rect::from_min_size(Pos2::new(rect.right() - S4 - bw.x, rect.top() + S4), bw);
    let (label, fill, fg) = if app.auto { ("⏸  Pausa  (P)", CARD, TEXT) } else { ("▶  Avvia  (P)", OK, Color32::BLACK) };
    if ui.put(r1, egui::Button::new(RichText::new(label).size(15.0).strong().color(fg)).fill(fill).rounding(10.0)).clicked() {
        app.set_auto(!app.auto);
    }
    let r2 = r1.translate(Vec2::new(-(bw.x + S2), 0.0));
    if ui.put(r2, egui::Button::new(RichText::new("■  Termina").size(15.0).color(TEXT)).fill(CARD).rounding(10.0)).clicked() {
        app.finish_session();
    }
    if let Guide::Holding(f) = app.guide {
        let c = Pos2::new(pr.left() - 26.0, pr.center().y);
        painter.circle_filled(c, 20.0, Color32::from_black_alpha(190));
        ring(&painter, c, 14.0, f, ACCENT);
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }
}
