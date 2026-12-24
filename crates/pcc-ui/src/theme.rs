use eframe::egui::{self, Button, Color32, CornerRadius, Frame, Margin, Rect, RichText, Stroke};

// 2027 Spatial CAD Studio — Obsidian-Graphite & Electric Ice-Cyan Palette

// Gamma-space integer premultiplication yields subtle CSS-like borders under egui-wgpu.
const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    Color32::from_rgba_premultiplied(
        ((r as u16 * a as u16 + 127) / 255) as u8,
        ((g as u16 * a as u16 + 127) / 255) as u8,
        ((b as u16 * a as u16 + 127) / 255) as u8,
        a,
    )
}

/// Return `c` with a dynamic runtime alpha (0..=255), preserving RGB for translucent inputs.
pub fn with_alpha(c: Color32, a: u8) -> Color32 {
    let [r, g, b, _] = c.to_srgba_unmultiplied();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

// Surfaces (#0a0c10 void -> #12151c panels -> #161a23 cards -> #1a1f29 hover)
pub const VOID_CANVAS: Color32 = Color32::from_rgb(10, 12, 16);
pub const PANEL_SURFACE: Color32 = Color32::from_rgb(18, 21, 28);
pub const GLASS_SURFACE: Color32 = rgba(18, 21, 28, 224);
pub const GLASS_STRONG: Color32 = rgba(15, 18, 25, 240);
pub const CARD_SURFACE: Color32 = Color32::from_rgb(22, 26, 35);
pub const INTERACTIVE_HOVER: Color32 = Color32::from_rgb(26, 31, 41);
pub const INTERACTIVE_ACTIVE: Color32 = Color32::from_rgb(32, 39, 54);

// Hairline specular & focus borders
pub const BORDER_HAIRLINE: Color32 = rgba(255, 255, 255, 22);
pub const BORDER_SUBTLE: Color32 = rgba(255, 255, 255, 36);
pub const BORDER_CYAN_SOFT: Color32 = rgba(56, 189, 248, 115);
pub const BORDER_CYAN_ACTIVE: Color32 = rgba(56, 189, 248, 204);

// Precision 2027 accents (Electric Ice-Cyan, Amber, Emerald, Soft Rose-Coral)
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_CYAN_HOVER: Color32 = Color32::from_rgb(125, 211, 252);
pub const INK_ON_CYAN: Color32 = Color32::from_rgb(7, 19, 26);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(251, 191, 36);
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(52, 211, 153);
pub const ACCENT_ROSE: Color32 = Color32::from_rgb(251, 113, 133);

// Soft tinted & solid semantic fills
pub const CYAN_TINT: Color32 = rgba(56, 189, 248, 30);
pub const EMERALD_TINT: Color32 = rgba(52, 211, 153, 30);
pub const AMBER_TINT: Color32 = rgba(251, 191, 36, 30);
pub const EMERALD_SOLID: Color32 = Color32::from_rgb(13, 118, 79);
pub const ROSE_SOLID: Color32 = Color32::from_rgb(142, 38, 58);

// Typography hierarchy
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(148, 163, 184);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(100, 116, 139);

// Standard ASPRS legend swatch colors
pub const SWATCH_GROUND: Color32 = Color32::from_rgb(173, 140, 97);
pub const SWATCH_LOW_MED_VEG: Color32 = Color32::from_rgb(107, 184, 92);
pub const SWATCH_VEG: Color32 = Color32::from_rgb(52, 168, 96);
pub const SWATCH_BUILDING: Color32 = Color32::from_rgb(236, 98, 86);
pub const SWATCH_ROAD: Color32 = Color32::from_rgb(108, 120, 142);
pub const SWATCH_WIRE: Color32 = Color32::from_rgb(245, 199, 51);
pub const SWATCH_POLE: Color32 = Color32::from_rgb(248, 148, 48);

// Standardized corner radii
pub const RADIUS_SM: f32 = 8.0;
pub const RADIUS_CARD: f32 = 10.0;
pub const RADIUS_WINDOW: f32 = 12.0;
pub const RADIUS_PILL: f32 = 18.0;

fn drop_shadow(offset_y: i8, blur: u8, alpha: u8) -> egui::epaint::Shadow {
    egui::epaint::Shadow {
        offset: [0, offset_y],
        blur,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, alpha),
    }
}

fn widget_vis(
    base: egui::style::WidgetVisuals,
    bg: Color32,
    weak: Color32,
    stroke: Color32,
    fg: Color32,
) -> egui::style::WidgetVisuals {
    egui::style::WidgetVisuals {
        bg_fill: bg,
        weak_bg_fill: weak,
        bg_stroke: Stroke::new(1.0_f32, stroke),
        fg_stroke: Stroke::new(1.0_f32, fg),
        corner_radius: CornerRadius::same(RADIUS_SM as u8),
        ..base
    }
}

/// Apply the 2027 Spatial CAD Studio dark-glass theme globally to an egui context.
pub fn apply_spatial_studio_theme(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.dark_mode = true;
    v.override_text_color = Some(TEXT_PRIMARY);
    v.panel_fill = PANEL_SURFACE;
    v.window_fill = GLASS_STRONG;
    v.extreme_bg_color = VOID_CANVAS;
    v.faint_bg_color = CARD_SURFACE;
    v.code_bg_color = VOID_CANVAS;
    v.window_corner_radius = CornerRadius::same(RADIUS_WINDOW as u8);
    v.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    v.window_shadow = drop_shadow(8, 24, 140);
    v.popup_shadow = drop_shadow(6, 18, 128);
    v.selection.bg_fill = CYAN_TINT;
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT_CYAN);
    let (h, a, cs, ca) = (
        INTERACTIVE_HOVER,
        INTERACTIVE_ACTIVE,
        BORDER_CYAN_SOFT,
        BORDER_CYAN_ACTIVE,
    );
    let w = &mut v.widgets;
    w.noninteractive = widget_vis(
        w.noninteractive,
        PANEL_SURFACE,
        PANEL_SURFACE,
        BORDER_HAIRLINE,
        TEXT_SECONDARY,
    );
    w.inactive = widget_vis(w.inactive, h, CARD_SURFACE, BORDER_HAIRLINE, TEXT_PRIMARY);
    w.hovered = widget_vis(w.hovered, a, h, cs, TEXT_PRIMARY);
    w.active = widget_vis(w.active, CYAN_TINT, a, ca, ACCENT_CYAN_HOVER);
    w.open = widget_vis(w.open, a, h, cs, TEXT_PRIMARY);

    let mut style = (*ctx.style()).clone();
    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.slider_width = 112.0;
    ctx.set_style(style);
}

/// Translucent floating dark-glass frame for HUD cards and overlays.
pub fn glass_frame() -> Frame {
    Frame::NONE
        .fill(GLASS_SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE))
        .corner_radius(RADIUS_WINDOW)
        .inner_margin(Margin::symmetric(12, 10))
        .shadow(drop_shadow(8, 22, 125))
}

/// Near-opaque elevated modal frame for dialogs (Extract AI, Command Palette).
/// Prevents background HUD cards and drawers from bleeding through modal content.
pub fn modal_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 19, 27, 250))
        .stroke(Stroke::new(1.0_f32, BORDER_CYAN_SOFT))
        .corner_radius(RADIUS_WINDOW)
        .inner_margin(Margin::symmetric(16, 14))
        .shadow(drop_shadow(12, 32, 185))
}

/// Translucent floating dark-glass pill frame (bottom dock, AI island).
pub fn glass_pill_frame(accent_stroke: Option<Color32>) -> Frame {
    Frame::NONE
        .fill(GLASS_STRONG)
        .stroke(Stroke::new(1.0_f32, accent_stroke.unwrap_or(BORDER_SUBTLE)))
        .corner_radius(RADIUS_PILL)
        .inner_margin(Margin::symmetric(12, 6))
        .shadow(drop_shadow(8, 24, 140))
}

/// Elevated rounded card frame for Review and Extract panels.
pub fn card_frame(accent: Option<Color32>) -> Frame {
    Frame::NONE
        .fill(CARD_SURFACE)
        .stroke(Stroke::new(1.0_f32, accent.unwrap_or(BORDER_HAIRLINE)))
        .corner_radius(RADIUS_CARD)
        .inner_margin(Margin::same(11))
}

/// Paint a crisp 3 px left-edge status accent stripe inside a rounded card rect.
pub fn paint_card_stripe(ui: &egui::Ui, rect: Rect, accent: Color32) {
    let stripe = Rect::from_min_max(
        egui::pos2(rect.left() + 1.5, rect.top() + 7.0),
        egui::pos2(rect.left() + 4.5, rect.bottom() - 7.0),
    );
    ui.painter().rect_filled(stripe, 2.0, accent);
}

/// Sleek pill-shaped toggle/CTA button; solid electric-cyan with dark ink when active.
pub fn pill_button(label: impl Into<String>, active: bool) -> Button<'static> {
    let (fill, stroke, text) = if active {
        (
            ACCENT_CYAN,
            ACCENT_CYAN_HOVER,
            RichText::new(label.into())
                .small()
                .strong()
                .color(INK_ON_CYAN),
        )
    } else {
        (
            INTERACTIVE_HOVER,
            BORDER_HAIRLINE,
            RichText::new(label.into()).small().color(TEXT_PRIMARY),
        )
    };
    Button::new(text)
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, stroke))
        .corner_radius(RADIUS_PILL)
}

/// Solid rounded action button with explicit fill and ink color.
pub fn accent_button(label: impl Into<String>, fill: Color32, ink: Color32) -> Button<'static> {
    Button::new(RichText::new(label.into()).small().strong().color(ink))
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(RADIUS_SM)
}

/// Compact rounded status pill with a leading indicator dot.
pub fn status_badge(ui: &mut egui::Ui, label: &str, accent: Color32, tint: Color32) {
    Frame::NONE
        .fill(tint)
        .stroke(Stroke::new(1.0_f32, accent))
        .corner_radius(RADIUS_PILL)
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(6.0, 6.0), egui::Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 3.0, accent);
                ui.label(RichText::new(label).small().strong().color(accent));
            });
        });
}

/// Slim rounded progress track with explicit width (safe inside unconstrained `egui::Area`).
pub fn progress_track_width(
    ui: &mut egui::Ui,
    width: f32,
    fraction: f32,
    accent: Color32,
    caption: &str,
) {
    let clamped = fraction.clamp(0.0, 1.0);
    if !caption.is_empty() {
        ui.label(RichText::new(caption).small().color(TEXT_SECONDARY));
        ui.add_space(2.0);
    }
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width.max(40.0), 6.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, INTERACTIVE_HOVER);
    if clamped > 0.0 {
        let fill_w = (rect.width() * clamped).max(6.0).min(rect.width());
        let fill_rect = Rect::from_min_size(rect.min, egui::vec2(fill_w, rect.height()));
        painter.rect_filled(fill_rect, 3.0, accent);
    }
}

/// Floating viewport HUD overlays (lens legend, guide card, measure HUD, dock pill, banners).
/// Sits above the 3D viewport (`Order::Background`) and strictly below dialogs & menus (`Order::Foreground`).
pub const HUD_OVERLAY_ORDER: egui::Order = egui::Order::Middle;

/// Floating / modal dialogs (Extract AI, Command Palette).
/// Sits strictly above all viewport HUD overlays and below hover tooltips (`Order::Tooltip`).
pub const DIALOG_ORDER: egui::Order = egui::Order::Foreground;

/// Slim rounded progress track filling available panel width.
pub fn progress_track(ui: &mut egui::Ui, fraction: f32, accent: Color32, caption: &str) {
    progress_track_width(ui, ui.available_width(), fraction, accent, caption);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG 2.1 relative luminance for an opaque sRGB Color32.
    fn relative_luminance(c: egui::Color32) -> f32 {
        let to_lin = |v: u8| {
            let s = v as f32 / 255.0;
            if s <= 0.03928 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * to_lin(c.r()) + 0.7152 * to_lin(c.g()) + 0.0722 * to_lin(c.b())
    }

    /// WCAG 2.1 contrast ratio between two opaque colors (1.0 ..= 21.0).
    fn contrast_ratio(a: egui::Color32, b: egui::Color32) -> f32 {
        let l1 = relative_luminance(a);
        let l2 = relative_luminance(b);
        let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn palette_tokens_match_locked_spatial_studio_spec() {
        assert_eq!(VOID_CANVAS, egui::Color32::from_rgb(0x0a, 0x0c, 0x10));
        assert_eq!(PANEL_SURFACE, egui::Color32::from_rgb(0x12, 0x15, 0x1c));
        assert_eq!(INTERACTIVE_HOVER, egui::Color32::from_rgb(0x1a, 0x1f, 0x29));
        assert_eq!(ACCENT_CYAN, egui::Color32::from_rgb(0x38, 0xbd, 0xf8));
        assert_eq!(ACCENT_CYAN_HOVER, egui::Color32::from_rgb(0x7d, 0xd3, 0xfc));
        assert_eq!(INK_ON_CYAN, egui::Color32::from_rgb(0x07, 0x13, 0x1a));
        assert_eq!(ACCENT_AMBER, egui::Color32::from_rgb(0xfb, 0xbf, 0x24));
        assert_eq!(ACCENT_EMERALD, egui::Color32::from_rgb(0x34, 0xd3, 0x99));
        assert_eq!(ACCENT_ROSE, egui::Color32::from_rgb(0xfb, 0x71, 0x85));
        assert_eq!(TEXT_PRIMARY, egui::Color32::from_rgb(0xf1, 0xf5, 0xf9));
        assert_eq!(TEXT_SECONDARY, egui::Color32::from_rgb(0x94, 0xa3, 0xb8));
        assert_eq!(TEXT_MUTED, egui::Color32::from_rgb(0x64, 0x74, 0x8b));
    }

    #[test]
    fn contrast_ratios_meet_wcag_aa_invariants() {
        // Primary text on all dark surfaces must exceed 10:1
        for surface in [VOID_CANVAS, PANEL_SURFACE, CARD_SURFACE, INTERACTIVE_HOVER] {
            let ratio = contrast_ratio(TEXT_PRIMARY, surface);
            assert!(
                ratio >= 10.0,
                "TEXT_PRIMARY contrast on {:?} was {:.2}, expected >= 10.0",
                surface,
                ratio
            );
        }
        // Secondary text on panel/card surfaces must meet WCAG AA (>= 4.5:1)
        for surface in [PANEL_SURFACE, CARD_SURFACE] {
            let ratio = contrast_ratio(TEXT_SECONDARY, surface);
            assert!(
                ratio >= 4.5,
                "TEXT_SECONDARY contrast on {:?} was {:.2}, expected >= 4.5",
                surface,
                ratio
            );
        }
        // Dark ink on electric cyan pills must meet WCAG AAA (>= 7.0:1)
        assert!(contrast_ratio(INK_ON_CYAN, ACCENT_CYAN) >= 7.0);
        assert!(contrast_ratio(INK_ON_CYAN, ACCENT_CYAN_HOVER) >= 7.0);
        // Solid action fills (emerald/rose) with primary text must meet WCAG AA (>= 4.5:1)
        for fill in [EMERALD_SOLID, ROSE_SOLID] {
            let ratio = contrast_ratio(TEXT_PRIMARY, fill);
            assert!(
                ratio >= 4.5,
                "TEXT_PRIMARY contrast on {:?} was {:.2}, expected >= 4.5",
                fill,
                ratio
            );
        }
        // Semantic accents on panel & card surfaces must be clearly legible (>= 4.5:1)
        for accent in [ACCENT_CYAN, ACCENT_AMBER, ACCENT_EMERALD, ACCENT_ROSE] {
            let ratio = contrast_ratio(accent, CARD_SURFACE);
            assert!(
                ratio >= 4.5,
                "accent {:?} contrast on CARD_SURFACE was {:.2}, expected >= 4.5",
                accent,
                ratio
            );
        }
    }

    #[test]
    fn apply_spatial_studio_theme_configures_visuals_and_spacing() {
        let ctx = egui::Context::default();
        apply_spatial_studio_theme(&ctx);
        let style = ctx.style();
        assert!(style.visuals.dark_mode);
        assert_eq!(style.visuals.panel_fill, PANEL_SURFACE);
        assert_eq!(style.visuals.extreme_bg_color, VOID_CANVAS);
        assert_eq!(style.visuals.selection.stroke.color, ACCENT_CYAN);
        assert_eq!(
            style.visuals.window_corner_radius,
            egui::CornerRadius::same(RADIUS_WINDOW as u8)
        );
        assert!(style.spacing.item_spacing.x >= 8.0);
        assert!(style.spacing.button_padding.x >= 10.0);
    }

    #[test]
    fn frame_helpers_produce_expected_surfaces_and_radii() {
        let g = glass_frame();
        assert_eq!(g.fill, GLASS_SURFACE);
        assert_eq!(
            g.corner_radius,
            egui::CornerRadius::same(RADIUS_WINDOW as u8)
        );

        let pill = glass_pill_frame(Some(BORDER_CYAN_ACTIVE));
        assert_eq!(pill.fill, GLASS_STRONG);
        assert_eq!(pill.stroke.color, BORDER_CYAN_ACTIVE);
        assert_eq!(
            pill.corner_radius,
            egui::CornerRadius::same(RADIUS_PILL as u8)
        );

        let card = card_frame(None);
        assert_eq!(card.fill, CARD_SURFACE);
        assert_eq!(card.stroke.color, BORDER_HAIRLINE);
        assert_eq!(
            card.corner_radius,
            egui::CornerRadius::same(RADIUS_CARD as u8)
        );
    }

    #[test]
    fn dialog_and_hud_zorder_layering_invariant() {
        assert!(egui::Order::Background < HUD_OVERLAY_ORDER);
        assert!(HUD_OVERLAY_ORDER < DIALOG_ORDER);
        assert!(DIALOG_ORDER < egui::Order::Tooltip);

        let panels_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/panels");
        for hud_file in ["hud.rs", "lens.rs", "viewport_panel.rs"] {
            let src = std::fs::read_to_string(panels_dir.join(hud_file))
                .unwrap_or_else(|e| panic!("read {hud_file}: {e}"));
            assert!(
                !src.contains("Order::Foreground"),
                "{hud_file} must use theme::HUD_OVERLAY_ORDER, not Order::Foreground (which covers dialogs)"
            );
        }
        for dialog_file in ["extract.rs", "chrome.rs"] {
            let src = std::fs::read_to_string(panels_dir.join(dialog_file))
                .unwrap_or_else(|e| panic!("read {dialog_file}: {e}"));
            assert!(
                src.contains("egui::Window::new(") && src.contains(".order(theme::DIALOG_ORDER)"),
                "{dialog_file} dialog windows must explicitly set .order(theme::DIALOG_ORDER)"
            );
            assert!(
                src.contains(".frame(theme::modal_frame())"),
                "{dialog_file} dialog windows must use theme::modal_frame() so background UI does not bleed through"
            );
        }
        assert!(
            modal_frame().fill.a() >= 245,
            "modal_frame() must be near-opaque (>= 245 alpha), got {}",
            modal_frame().fill.a()
        );
        let chrome_src =
            std::fs::read_to_string(panels_dir.join("chrome.rs")).expect("read chrome.rs");
        assert!(
            chrome_src.contains("pcc_palette_scroll"),
            "Command Palette must wrap its command list in a bounded ScrollArea so it fits 1280x720"
        );
    }
}
