use omarealsearch_core as core;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{Emitter, Manager};

struct State {
    index: Mutex<Option<Arc<core::Index>>>,
    settings: Mutex<core::Settings>,
    initial_query: String,
    initial_source: bool,
    watch_stop: Mutex<Arc<AtomicBool>>,
}

/// Parse `--query <text>`, `--query=<text>`, `--source`, and bare words as query.
/// Used by the KDE Plasma panel widget: omarealsearch --query "ext:rs main"
pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> (String, bool) {
    let mut query: Vec<String> = Vec::new();
    let mut source = false;
    let mut it = args.into_iter().peekable();
    while let Some(a) = it.next() {
        if a == "--query" || a == "-q" {
            if let Some(v) = it.next() {
                query.push(v);
            }
        } else if let Some(v) = a.strip_prefix("--query=") {
            query.push(v.to_string());
        } else if a == "--source" || a == "-s" {
            source = true;
        } else if a == "--" {
            query.extend(it.by_ref());
        } else if !a.starts_with('-') {
            query.push(a);
        }
    }
    (query.join(" "), source)
}

#[derive(Serialize)]
struct InitialQuery {
    query: String,
    source: bool,
}

#[tauri::command]
fn initial_query(state: tauri::State<State>) -> InitialQuery {
    InitialQuery {
        query: state.initial_query.clone(),
        source: state.initial_source,
    }
}

#[derive(Serialize)]
struct IndexStatus {
    memory_mb: f64,
    rss_mb: f64,
    memory_limit_mb: u64,
    truncated: bool,
    limit_reason: Option<String>,
    files: usize,
    built_at: i64,
    roots: Vec<String>,
    skipped_dirs: u64,
    has_index: bool,
}

fn status_of(idx: &Option<Arc<core::Index>>, settings: &core::Settings) -> IndexStatus {
    match idx {
        Some(i) => IndexStatus {
            memory_mb: i.approx_memory_bytes() as f64 / 1048576.0,
            rss_mb: core::process_rss_bytes() as f64 / 1048576.0,
            memory_limit_mb: settings.memory_limit_mb,
            truncated: i.truncated,
            limit_reason: i.limit_reason.clone(),
            files: i.len(),
            built_at: i.built_at,
            roots: i.roots.clone(),
            skipped_dirs: i.skipped_dirs,
            has_index: true,
        },
        None => IndexStatus {
            memory_mb: 0.0,
            rss_mb: core::process_rss_bytes() as f64 / 1048576.0,
            memory_limit_mb: settings.memory_limit_mb,
            truncated: false,
            limit_reason: None,
            files: 0,
            built_at: 0,
            roots: vec![],
            skipped_dirs: 0,
            has_index: false,
        },
    }
}

#[tauri::command]
fn get_settings(state: tauri::State<State>) -> core::Settings {
    state.settings.lock().unwrap().clone()
}

#[tauri::command]
fn save_settings(
    app: tauri::AppHandle,
    state: tauri::State<State>,
    settings: core::Settings,
) -> Result<(), String> {
    core::save_settings(&settings)?;
    let _ = core::set_autostart(settings.autostart_index);
    *state.settings.lock().unwrap() = settings;
    start_watcher(&app);
    Ok(())
}

/// v8 inotify watcher: on filesystem change, incrementally refresh the
/// index (changed dirs only) and notify the UI. Replaces periodic rebuild.
fn start_watcher(app: &tauri::AppHandle) {
    let state = app.state::<State>();
    // Stop the previous generation, install a fresh stop flag.
    let stop = Arc::new(AtomicBool::new(false));
    {
        let mut cur = state.watch_stop.lock().unwrap();
        cur.store(true, Ordering::Relaxed);
        *cur = stop.clone();
    }
    let settings = state.settings.lock().unwrap().clone();
    if !settings.watch_index {
        return;
    }
    let app2 = app.clone();
    std::thread::spawn(move || {
        let roots = settings.roots.clone();
        let excludes = settings.excludes.clone();
        core::watch_loop(&roots, &excludes, &stop, move || {
            let state = app2.state::<State>();
            let settings = state.settings.lock().unwrap().clone();
            let old = state.index.lock().unwrap().take();
            let idx = match &old {
                Some(o) if o.roots == core::normalize_roots(&settings.roots) => {
                    core::refresh_index_limited(
                        o,
                        &settings.roots,
                        &settings.excludes,
                        settings.limits(),
                    )
                    .0
                }
                _ => core::build_index_limited(
                    &settings.roots,
                    &settings.excludes,
                    settings.limits(),
                ),
            };
            let _ = core::save_index(&idx);
            *state.index.lock().unwrap() = Some(Arc::new(idx));
            let _ = app2.emit("index-updated", ());
        });
    });
}

#[tauri::command]
fn index_status(state: tauri::State<State>) -> IndexStatus {
    let settings = state.settings.lock().unwrap().clone();
    status_of(&state.index.lock().unwrap(), &settings)
}

#[tauri::command]
async fn rebuild_index(state: tauri::State<'_, State>) -> Result<IndexStatus, String> {
    let settings = state.settings.lock().unwrap().clone();
    // Take the old index out instead of cloning it: v4 deep-cloned the
    // whole index here and on every search, which is what OOM-killed it.
    let old = state.index.lock().unwrap().take();
    let limits = settings.limits();
    let idx = tauri::async_runtime::spawn_blocking(move || {
        // Incremental when roots match: only changed dirs are re-read.
        let idx = match &old {
            Some(o) if o.roots == core::normalize_roots(&settings.roots) => {
                core::refresh_index_limited(o, &settings.roots, &settings.excludes, limits).0
            }
            _ => core::build_index_limited(&settings.roots, &settings.excludes, limits),
        };
        let _ = core::save_index(&idx);
        idx
    })
    .await
    .map_err(|e| e.to_string())?;
    let idx = Arc::new(idx);
    let st = status_of(&Some(idx.clone()), &state.settings.lock().unwrap());
    *state.index.lock().unwrap() = Some(idx);
    Ok(st)
}

#[tauri::command]
fn search_name(
    state: tauri::State<State>,
    query: String,
    sort: String,
    desc: bool,
) -> Result<core::SearchResult<core::Entry>, String> {
    let idx = state
        .index
        .lock()
        .unwrap()
        .clone()
        .ok_or("no index yet — build the index first")?;
    core::search_name_checked(&idx, &query, &sort, desc, 5000)
}

#[tauri::command]
async fn search_content(
    state: tauri::State<'_, State>,
    roots: Vec<String>,
    query: String,
    exts: Vec<String>,
    case_sensitive: bool,
    use_regex: bool,
) -> Result<core::SearchResult<core::ContentHit>, String> {
    let settings = state.settings.lock().unwrap().clone();
    let excludes = settings.excludes.clone();
    let index = state.index.lock().unwrap().clone(); // Arc clone, not deep
    tauri::async_runtime::spawn_blocking(move || match (&index, roots.is_empty()) {
        (Some(idx), true) => core::search_content_indexed_limited(
            idx,
            &query,
            &exts,
            case_sensitive,
            use_regex,
            1000,
            settings.content_limit_bytes(),
        ),
        _ => {
            let roots = if roots.is_empty() {
                core::default_roots()
            } else {
                roots
            };
            let idx = core::build_index_limited(&roots, &excludes, settings.limits());
            core::search_content_indexed_limited(
                &idx,
                &query,
                &exts,
                case_sensitive,
                use_regex,
                1000,
                settings.content_limit_bytes(),
            )
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn search_all(
    state: tauri::State<'_, State>,
    query: String,
    mode: String,
    sort: String,
    desc: bool,
    exts: Vec<String>,
    case_sensitive: bool,
    use_regex: bool,
) -> Result<core::UnifiedResult, String> {
    let settings = state.settings.lock().unwrap().clone();
    let index = state
        .index
        .lock()
        .unwrap()
        .clone() // Arc clone only; v4 deep-cloned the index per keystroke
        .ok_or("no index yet — build the index first")?;
    tauri::async_runtime::spawn_blocking(move || {
        core::search_all_limited(
            &index,
            &query,
            &mode,
            &sort,
            desc,
            &exts,
            case_sensitive,
            use_regex,
            5000,
            settings.limits().memory_bytes,
            settings.content_limit_bytes(),
        )
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    core::record_open(&path);
    core::open_path(&path)
}

#[tauri::command]
fn open_folder(path: String) -> Result<(), String> {
    core::open_folder_of(&path)
}

#[tauri::command]
fn default_roots() -> Vec<String> {
    core::default_roots()
}

// ---- v8 commands ----
#[tauri::command]
fn preview_file(path: String) -> core::Preview {
    core::preview_file(&path)
}
#[tauri::command]
fn batch_copy(paths: Vec<String>, dest_dir: String) -> core::BatchResult {
    core::batch_copy(&paths, &dest_dir)
}
#[tauri::command]
fn batch_move(paths: Vec<String>, dest_dir: String) -> core::BatchResult {
    core::batch_move(&paths, &dest_dir)
}
#[tauri::command]
fn batch_trash(paths: Vec<String>) -> core::BatchResult {
    core::batch_trash(&paths)
}
#[tauri::command]
fn export_paths(paths: Vec<String>, format: String) -> Result<String, String> {
    core::export_paths(&paths, &format)
}
#[tauri::command]
fn recent_paths() -> Vec<String> {
    core::recent_paths(30)
}
#[tauri::command]
fn check_update(state: tauri::State<State>) -> Result<core::UpdateInfo, String> {
    let url = state.settings.lock().unwrap().update_url.clone();
    core::check_update(&url, env!("CARGO_PKG_VERSION"))
}
#[tauri::command]
fn export_error_log() -> Result<String, String> {
    core::export_error_log()
}
#[tauri::command]
fn export_settings() -> Result<String, String> {
    core::export_settings()
}
#[tauri::command]
fn import_settings(state: tauri::State<State>, path: String) -> Result<core::Settings, String> {
    let s = core::import_settings(&path)?;
    *state.settings.lock().unwrap() = s.clone();
    Ok(s)
}
#[tauri::command]
fn log_error(msg: String) {
    core::append_error_log(&msg);
}

pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let minimized = args.iter().any(|a| a == "--minimized" || a == "--tray");
    let index_on_start = args.iter().any(|a| a == "--index-on-start");
    let (start_query, start_source) = parse_args(args.into_iter());
    let settings = core::load_settings();
    let tray_enabled = settings.tray_enabled;
    let shortcut = settings.global_shortcut.clone();
    let index = core::load_index_limited(settings.limits()).map(Arc::new);
    tauri::Builder::default()
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state() == tauri_plugin_global_shortcut::ShortcutState::Pressed {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                            let _ = app.emit("focus-search", ());
                        }
                    }
                })
                .build(),
        )
        .manage(State {
            index: Mutex::new(index),
            settings: Mutex::new(settings),
            initial_query: start_query,
            initial_source: start_source,
            watch_stop: Mutex::new(Arc::new(AtomicBool::new(false))),
        })
        .setup(move |app| {
            use tauri_plugin_global_shortcut::GlobalShortcutExt;
            if !shortcut.trim().is_empty() {
                if let Err(e) = app.global_shortcut().register(shortcut.as_str()) {
                    core::append_error_log(&format!("global shortcut {shortcut}: {e}"));
                }
            }
            if tray_enabled {
                let show = tauri::menu::MenuItem::with_id(
                    app,
                    "show",
                    "OMA-RealSearch 열기",
                    true,
                    None::<&str>,
                )?;
                let quit = tauri::menu::MenuItem::with_id(app, "quit", "종료", true, None::<&str>)?;
                let menu = tauri::menu::Menu::with_items(app, &[&show, &quit])?;
                let icon = app.default_window_icon().cloned();
                let mut builder = tauri::tray::TrayIconBuilder::new()
                    .menu(&menu)
                    .tooltip("OMA-RealSearch")
                    .on_menu_event(|app, event| match event.id.as_ref() {
                        "show" => {
                            if let Some(w) = app.get_webview_window("main") {
                                let _ = w.show();
                                let _ = w.set_focus();
                            }
                        }
                        "quit" => app.exit(0),
                        _ => {}
                    })
                    .on_tray_icon_event(|tray, event| {
                        if let tauri::tray::TrayIconEvent::Click { .. } = event {
                            if let Some(w) = tray.app_handle().get_webview_window("main") {
                                let _ = w.show();
                                let _ = w.set_focus();
                            }
                        }
                    });
                if let Some(icon) = icon {
                    builder = builder.icon(icon);
                }
                let _ = builder.build(app);
            }
            if minimized {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.hide();
                }
            }
            start_watcher(app.handle());
            if index_on_start {
                let handle = app.handle().clone();
                std::thread::spawn(move || {
                    let state = handle.state::<State>();
                    let settings = state.settings.lock().unwrap().clone();
                    let old = state.index.lock().unwrap().take();
                    let idx = match &old {
                        Some(o) => {
                            core::refresh_index_limited(
                                o,
                                &settings.roots,
                                &settings.excludes,
                                settings.limits(),
                            )
                            .0
                        }
                        None => core::build_index_limited(
                            &settings.roots,
                            &settings.excludes,
                            settings.limits(),
                        ),
                    };
                    let _ = core::save_index(&idx);
                    *state.index.lock().unwrap() = Some(Arc::new(idx));
                    let _ = handle.emit("index-updated", ());
                });
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            // Close hides to tray when tray is enabled (watcher keeps running).
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let state = window.state::<State>();
                if state.settings.lock().unwrap().tray_enabled {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            index_status,
            rebuild_index,
            search_name,
            search_content,
            search_all,
            open_path,
            open_folder,
            default_roots,
            initial_query,
            preview_file,
            batch_copy,
            batch_move,
            batch_trash,
            export_paths,
            recent_paths,
            check_update,
            export_error_log,
            export_settings,
            import_settings,
            log_error
        ])
        .run(tauri::generate_context!())
        .expect("error while running OMA-RealSearch");
}
