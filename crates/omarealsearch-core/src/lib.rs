//! OMA-RealSearch core: file-name index + source content search.
//!
//! v5 memory redesign. Bufflo's PC kernel OOM-killed v4 at ~9.5 GB anon RSS.
//! Causes in v4: every entry owned four heap Strings (name/path/dir/lower),
//! and the Tauri layer deep-cloned the whole index for every search.
//! v5 stores all paths once in a single byte arena plus one fixed-size
//! record per entry (no name/dir/lowercase duplicates), enforces a hard
//! memory/entry cap while building, and the app shares the index via Arc.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MEMORY_LIMIT_MB: u64 = 1024;
pub const DEFAULT_MAX_ENTRIES: usize = 2_000_000;
pub const DEFAULT_MAX_CONTENT_FILE_KB: u64 = 1024;

pub const DEFAULT_EXCLUDES: &[&str] = &[
    "node_modules",
    "target",
    ".git",
    ".cache",
    ".cargo",
    ".rustup",
    ".local",
    "proc",
    "sys",
    "dev",
    "run",
    "snap",
    ".Trash",
    ".Trash-1000",
    "lost+found",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".svn",
    ".hg",
    ".mozilla",
    ".var",
    ".npm",
    ".yarn",
    ".pnpm-store",
    ".gradle",
    ".m2",
    ".nuget",
    ".wine",
    ".steam",
    ".snapshots",
    "timeshift",
];

/// Absolute prefixes never descended into, whatever the roots/excludes say.
const SYSTEM_PREFIXES: &[&str] = &[
    "/proc",
    "/sys",
    "/dev",
    "/run",
    "/snap",
    "/var/lib/snapd",
    "/lost+found",
];

pub const SOURCE_EXTS: &[&str] = &[
    "rs", "js", "ts", "tsx", "jsx", "py", "go", "java", "c", "h", "cpp", "hpp", "cs", "rb", "php",
    "html", "css", "scss", "md", "txt", "json", "toml", "yaml", "yml", "sh", "sql", "kt", "swift",
    "lua", "pl", "xml", "ini", "cfg", "log", "csv", "tsv",
];

/// One result row handed to the UI. Allocated only for shown rows (<= limit),
/// never for the whole index.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    pub name: String,
    pub path: String,
    pub dir: String,
    pub size: u64,
    pub modified: i64,
    pub is_dir: bool,
}

/// Fixed-size index record: the path lives once in `Index::paths`.
/// name/dir are slices of that path, so they cost nothing extra.
#[derive(Clone, Copy, Debug)]
struct Record {
    off: u32,
    len: u32,
    name_rel: u32,
    modified: i32,
    size: u64,
    is_dir: bool,
}

#[derive(Clone, Copy, Debug)]
struct DirRecord {
    off: u32,
    len: u32,
    mtime: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub memory_bytes: u64,
    pub max_entries: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            memory_bytes: DEFAULT_MEMORY_LIMIT_MB * 1024 * 1024,
            max_entries: DEFAULT_MAX_ENTRIES,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Index {
    records: Vec<Record>,
    paths: Vec<u8>,
    dir_records: Vec<DirRecord>,
    dir_paths: Vec<u8>,
    pub built_at: i64,
    pub roots: Vec<String>,
    pub skipped_dirs: u64,
    /// True when building stopped early at the memory/entry cap. The index
    /// is partial and the UI must warn instead of pretending it is complete.
    pub truncated: bool,
    pub limit_reason: Option<String>,
    /// v8 trigram inverted index over lowercased file names (ASCII names).
    /// Narrows substring searches to a candidate set; verification still
    /// runs the full predicate, so results are identical to a full scan.
    trigram: HashMap<u32, Vec<u8>>, // delta-varint compressed postings
    pub trigram_postings: usize,
    trigram_bytes: usize,
}

impl Index {
    pub fn len(&self) -> usize {
        self.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    pub fn path(&self, i: usize) -> &str {
        let r = &self.records[i];
        // Paths enter the arena as &str, so this is always valid UTF-8.
        std::str::from_utf8(&self.paths[r.off as usize..(r.off + r.len) as usize]).unwrap_or("")
    }
    pub fn name(&self, i: usize) -> &str {
        let r = &self.records[i];
        let start = (r.off + r.name_rel) as usize;
        std::str::from_utf8(&self.paths[start..(r.off + r.len) as usize]).unwrap_or("")
    }
    pub fn dir(&self, i: usize) -> &str {
        let r = &self.records[i];
        let end = if r.name_rel == 0 {
            r.off as usize
        } else {
            (r.off + r.name_rel - 1) as usize
        };
        std::str::from_utf8(&self.paths[r.off as usize..end]).unwrap_or("")
    }
    pub fn entry(&self, i: usize) -> Entry {
        let r = &self.records[i];
        Entry {
            name: self.name(i).to_string(),
            path: self.path(i).to_string(),
            dir: self.dir(i).to_string(),
            size: r.size,
            modified: r.modified as i64,
            is_dir: r.is_dir,
        }
    }
    /// Resident size of the index structures themselves (arena capacities +
    /// fixed records). This is what the memory cap is enforced against.
    pub fn approx_memory_bytes(&self) -> u64 {
        (self.paths.capacity()
            + self.records.capacity() * std::mem::size_of::<Record>()
            + self.dir_paths.capacity()
            + self.dir_records.capacity() * std::mem::size_of::<DirRecord>()
            + self.roots.iter().map(|r| r.len() + 32).sum::<usize>()
            + self.trigram_bytes
            + self.trigram.len() * 64) as u64
    }
    fn dir_mtime(&self, dir: &str) -> Option<i64> {
        let blob = &self.dir_paths;
        self.dir_records
            .binary_search_by(|d| {
                let s = std::str::from_utf8(&blob[d.off as usize..(d.off + d.len) as usize])
                    .unwrap_or("");
                s.cmp(dir)
            })
            .ok()
            .map(|i| self.dir_records[i].mtime)
    }
}

/// Builds an Index under a hard cap. `push` returns false once the cap is
/// hit; callers must stop walking instead of pushing on into OOM.
pub struct IndexBuilder {
    idx: Index,
    limits: Limits,
}

impl IndexBuilder {
    pub fn new(limits: Limits) -> Self {
        IndexBuilder {
            idx: Index::default(),
            limits,
        }
    }
    pub fn with_roots(mut self, roots: &[String]) -> Self {
        self.idx.roots = roots.to_vec();
        self.idx.built_at = now_secs();
        self
    }
    /// Pre-size arenas (refresh path) so growth never copies a huge blob.
    pub fn reserve(&mut self, path_bytes: usize, entries: usize) {
        let cap = self.limits.memory_bytes as usize;
        self.idx.paths.reserve(path_bytes.min(cap));
        self.idx
            .records
            .reserve(entries.min(self.limits.max_entries));
    }
    pub fn len(&self) -> usize {
        self.idx.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.idx.records.is_empty()
    }
    pub fn truncated(&self) -> bool {
        self.idx.truncated
    }
    fn projected_bytes(&self, extra_path: usize, extra_dir_path: usize) -> u64 {
        // Used bytes (not capacity) plus 25% headroom for allocator/growth,
        // so the cap trips before resident memory actually reaches it.
        let used = self.idx.paths.len()
            + extra_path
            + (self.idx.records.len() + 1) * std::mem::size_of::<Record>()
            + self.idx.dir_paths.len()
            + extra_dir_path
            + (self.idx.dir_records.len() + 1) * std::mem::size_of::<DirRecord>();
        (used as u64).saturating_mul(5) / 4 + 64 * 1024
    }
    fn trip(&mut self, reason: String) -> bool {
        self.idx.truncated = true;
        if self.idx.limit_reason.is_none() {
            self.idx.limit_reason = Some(reason);
        }
        false
    }
    pub fn push(&mut self, path: &str, size: u64, modified: i64, is_dir: bool) -> bool {
        if self.idx.truncated {
            return false;
        }
        if self.idx.records.len() >= self.limits.max_entries {
            return self.trip(format!(
                "entry cap reached ({} entries); index is partial — narrow the roots or raise the cap in Settings",
                self.limits.max_entries
            ));
        }
        if self.projected_bytes(path.len(), 0) > self.limits.memory_bytes {
            return self.trip(format!(
                "memory cap reached ({} MB) at {} entries; index is partial — narrow the roots, add excludes, or raise the cap in Settings",
                self.limits.memory_bytes / 1048576,
                self.idx.records.len()
            ));
        }
        let off = match u32::try_from(self.idx.paths.len()) {
            Ok(v) => v,
            Err(_) => return self.trip("path arena exceeds 4 GB; index is partial".into()),
        };
        let name_rel = path.rfind('/').map(|i| i as u32 + 1).unwrap_or(0);
        self.idx.paths.extend_from_slice(path.as_bytes());
        self.idx.records.push(Record {
            off,
            len: path.len() as u32,
            name_rel,
            modified: modified.clamp(0, i32::MAX as i64) as i32,
            size: if is_dir { 0 } else { size },
            is_dir,
        });
        true
    }
    pub fn push_entry(&mut self, e: &Entry) -> bool {
        self.push(&e.path, e.size, e.modified, e.is_dir)
    }
    pub fn set_dir_mtime(&mut self, dir: &str, mtime: i64) {
        if self.idx.truncated {
            return;
        }
        if self.projected_bytes(0, dir.len()) > self.limits.memory_bytes {
            self.trip(format!(
                "memory cap reached ({} MB); index is partial",
                self.limits.memory_bytes / 1048576
            ));
            return;
        }
        if let Ok(off) = u32::try_from(self.idx.dir_paths.len()) {
            self.idx.dir_paths.extend_from_slice(dir.as_bytes());
            self.idx.dir_records.push(DirRecord {
                off,
                len: dir.len() as u32,
                mtime,
            });
        }
    }
    pub fn finish(mut self) -> Index {
        // Sort dir mtimes for binary search; dedup keeps the last write.
        let blob = &self.idx.dir_paths;
        self.idx.dir_records.sort_by(|a, b| {
            let sa = &blob[a.off as usize..(a.off + a.len) as usize];
            let sb = &blob[b.off as usize..(b.off + b.len) as usize];
            sa.cmp(sb)
        });
        let blob = &self.idx.dir_paths;
        self.idx.dir_records.dedup_by(|a, b| {
            blob[a.off as usize..(a.off + a.len) as usize]
                == blob[b.off as usize..(b.off + b.len) as usize]
        });
        let budget = (self.limits.memory_bytes / 3).min(48 * 1024 * 1024) as usize;
        self.idx.build_trigram(budget);
        self.idx.paths.shrink_to_fit();
        self.idx.records.shrink_to_fit();
        self.idx.dir_paths.shrink_to_fit();
        self.idx.dir_records.shrink_to_fit();
        self.idx
    }
}

fn default_memory_limit_mb() -> u64 {
    DEFAULT_MEMORY_LIMIT_MB
}
fn default_max_entries() -> usize {
    DEFAULT_MAX_ENTRIES
}
fn default_max_content_file_kb() -> u64 {
    DEFAULT_MAX_CONTENT_FILE_KB
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub roots: Vec<String>,
    pub excludes: Vec<String>,
    pub auto_refresh: bool,
    pub refresh_minutes: u32,
    pub lang: String,
    pub theme: String,
    #[serde(default = "default_memory_limit_mb")]
    pub memory_limit_mb: u64,
    #[serde(default = "default_max_entries")]
    pub max_entries: usize,
    #[serde(default = "default_max_content_file_kb")]
    pub max_content_file_kb: u64,
    /// v8: inotify file-watch incremental index (replaces periodic rebuild).
    #[serde(default = "default_true")]
    pub watch_index: bool,
    #[serde(default)]
    pub saved_searches: Vec<String>,
    #[serde(default)]
    pub favorite_folders: Vec<String>,
    /// v8: start at login (minimized) and refresh the index then.
    #[serde(default)]
    pub autostart_index: bool,
    #[serde(default = "default_true")]
    pub tray_enabled: bool,
    #[serde(default = "default_shortcut")]
    pub global_shortcut: String,
    /// v8: optional JSON URL ({"version":"0.9.0"}) for update checks.
    #[serde(default)]
    pub update_url: String,
}
fn default_true() -> bool {
    true
}
fn default_shortcut() -> String {
    "CommandOrControl+Shift+Space".into()
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            roots: default_roots(),
            excludes: DEFAULT_EXCLUDES.iter().map(|s| s.to_string()).collect(),
            auto_refresh: false,
            refresh_minutes: 30,
            lang: "en".into(),
            theme: "caramel".into(),
            memory_limit_mb: DEFAULT_MEMORY_LIMIT_MB,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_content_file_kb: DEFAULT_MAX_CONTENT_FILE_KB,
            watch_index: true,
            saved_searches: vec![],
            favorite_folders: vec![],
            autostart_index: false,
            tray_enabled: true,
            global_shortcut: default_shortcut(),
            update_url: String::new(),
        }
    }
}

impl Settings {
    pub fn limits(&self) -> Limits {
        Limits {
            memory_bytes: self.memory_limit_mb.clamp(64, 16384) * 1024 * 1024,
            max_entries: self.max_entries.clamp(10_000, 20_000_000),
        }
    }
    pub fn content_limit_bytes(&self) -> u64 {
        self.max_content_file_kb.clamp(16, 16384) * 1024
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContentHit {
    pub path: String,
    pub line: u64,
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResult<T> {
    pub items: Vec<T>,
    pub total: usize,
    pub elapsed_ms: u64,
    pub truncated: bool,
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local/share"));
    base.join("omarealsearch")
}

pub fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Actual resident set size of this process (Linux /proc), 0 if unknown.
/// Shown in the UI next to the index estimate so the cap is honest.
pub fn process_rss_bytes() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    return kb * 1024;
                }
            }
        }
    }
    0
}

/// Home + mounted drives under /mnt and /media (from /proc/mounts).
pub fn default_roots() -> Vec<String> {
    let mut roots = vec![home_dir().to_string_lossy().into_owned()];
    if let Ok(mounts) = std::fs::read_to_string("/proc/mounts") {
        for line in mounts.lines() {
            let mut it = line.split_whitespace();
            let _dev = it.next();
            if let Some(mp) = it.next() {
                let mp = mp.replace("\\040", " ");
                if (mp.starts_with("/mnt/") || mp.starts_with("/media/")) && !roots.contains(&mp) {
                    roots.push(mp);
                }
            }
        }
    }
    normalize_roots(&roots)
}

fn is_system_path(p: &Path) -> bool {
    SYSTEM_PREFIXES.iter().any(|pre| p.starts_with(pre))
}

/// Drop duplicate roots and roots already covered by a parent root
/// (indexing /home/z and /home/z/data twice doubles memory for nothing),
/// and drop system roots outright.
pub fn normalize_roots(roots: &[String]) -> Vec<String> {
    let mut paths: Vec<PathBuf> = roots
        .iter()
        .map(|r| PathBuf::from(r.trim()))
        .filter(|p| !p.as_os_str().is_empty() && !is_system_path(p))
        .collect();
    paths.sort_by_key(|p| p.components().count());
    let mut kept: Vec<PathBuf> = Vec::new();
    for p in paths {
        if kept.iter().any(|k| p.starts_with(k)) {
            continue;
        }
        kept.push(p);
    }
    kept.iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

fn mount_points() -> HashSet<PathBuf> {
    let mut set = HashSet::new();
    if let Ok(mounts) = std::fs::read_to_string("/proc/mounts") {
        for line in mounts.lines() {
            let mut it = line.split_whitespace();
            let _dev = it.next();
            if let Some(mp) = it.next() {
                let mp = mp.replace("\\040", " ");
                if mp != "/" {
                    set.insert(PathBuf::from(mp));
                }
            }
        }
    }
    set
}

fn excluded(name: &str, excludes: &HashSet<String>) -> bool {
    excludes.contains(name)
}

struct WalkCtx {
    excludes: HashSet<String>,
    mounts: HashSet<PathBuf>,
    roots: HashSet<PathBuf>,
}

impl WalkCtx {
    fn new(roots: &[String], excludes: &[String]) -> Self {
        WalkCtx {
            excludes: excludes.iter().cloned().collect(),
            mounts: mount_points(),
            roots: roots.iter().map(PathBuf::from).collect(),
        }
    }
    /// Descend into `dir`? Excluded names, system prefixes, and nested
    /// mount points (already covered by their own root, or foreign
    /// filesystems) are listed as entries but never walked.
    fn descend(&self, dir: &Path, name: &str) -> bool {
        !excluded(name, &self.excludes)
            && !is_system_path(dir)
            && (self.roots.contains(dir) || !self.mounts.contains(dir))
    }
}

fn entry_meta(ent: &std::fs::DirEntry) -> (u64, i64) {
    let meta = ent.metadata().ok();
    let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let modified = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    (size, modified)
}

/// Directory mtime in nanoseconds. v8 stored whole seconds, so a file
/// added/deleted within the same second as the last index build left
/// the dir looking unchanged and refresh reused the stale child list.
fn dir_mtime_nanos(dir: &Path) -> i64 {
    std::fs::metadata(dir)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

/// Walk roots and build the name index under `limits`. Symlinked dirs are
/// not followed; unreadable dirs are counted as skipped, never fatal.
/// Stops at the cap and returns a partial, `truncated` index.
pub fn build_index_limited(roots: &[String], excludes: &[String], limits: Limits) -> Index {
    let roots = normalize_roots(roots);
    let ctx = WalkCtx::new(&roots, excludes);
    let mut b = IndexBuilder::new(limits).with_roots(&roots);
    let mut skipped = 0u64;
    'outer: for root in &roots {
        let rp = PathBuf::from(root);
        if !rp.is_dir() {
            continue;
        }
        let mut stack: Vec<PathBuf> = vec![rp];
        while let Some(dir) = stack.pop() {
            if b.truncated() {
                break 'outer;
            }
            b.set_dir_mtime(&dir.to_string_lossy(), dir_mtime_nanos(&dir));
            let rd = match std::fs::read_dir(&dir) {
                Ok(r) => r,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            for ent in rd.flatten() {
                let Ok(ft) = ent.file_type() else { continue };
                let name = ent.file_name().to_string_lossy().into_owned();
                let path = ent.path();
                let (size, modified) = entry_meta(&ent);
                if !b.push(&path.to_string_lossy(), size, modified, ft.is_dir()) {
                    break 'outer;
                }
                if ft.is_dir() && ctx.descend(&path, &name) {
                    stack.push(path);
                }
            }
        }
    }
    let mut idx = b.finish();
    idx.skipped_dirs = skipped;
    idx
}

pub fn build_index(roots: &[String], excludes: &[String]) -> Index {
    build_index_limited(roots, excludes, Limits::default())
}

// ---- Binary index file (ORS5; reads ORS3 from v3/v4) ----
// Streamed both ways: the whole file is never held in memory next to the
// index it is building (that doubling was part of the v4 peak).
fn write_varint<W: Write>(w: &mut W, mut v: u64) -> std::io::Result<()> {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            return w.write_all(&[b]);
        }
        w.write_all(&[b | 0x80])?;
    }
}
fn read_varint<R: Read>(r: &mut R) -> Option<u64> {
    let (mut v, mut shift) = (0u64, 0u32);
    loop {
        let mut buf = [0u8; 1];
        r.read_exact(&mut buf).ok()?;
        let b = buf[0];
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}
fn write_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    write_varint(w, s.len() as u64)?;
    w.write_all(s.as_bytes())
}
fn read_str_into<R: Read>(r: &mut R, buf: &mut Vec<u8>) -> Option<()> {
    let n = read_varint(r)? as usize;
    if n > 1_000_000 {
        return None;
    }
    buf.clear();
    buf.resize(n, 0);
    r.read_exact(buf).ok()?;
    Some(())
}

pub fn write_index<W: Write>(idx: &Index, w: &mut W) -> std::io::Result<()> {
    w.write_all(b"ORS5")?;
    write_varint(w, idx.built_at as u64)?;
    write_varint(w, idx.skipped_dirs)?;
    w.write_all(&[idx.truncated as u8])?;
    write_str(w, idx.limit_reason.as_deref().unwrap_or(""))?;
    write_varint(w, idx.roots.len() as u64)?;
    for r in &idx.roots {
        write_str(w, r)?;
    }
    write_varint(w, idx.dir_records.len() as u64)?;
    for d in &idx.dir_records {
        let s = std::str::from_utf8(&idx.dir_paths[d.off as usize..(d.off + d.len) as usize])
            .unwrap_or("");
        write_str(w, s)?;
        write_varint(w, d.mtime as u64)?;
    }
    write_varint(w, idx.records.len() as u64)?;
    for (i, r) in idx.records.iter().enumerate() {
        write_str(w, idx.path(i))?;
        write_varint(w, r.size)?;
        write_varint(w, r.modified as u64)?;
        w.write_all(&[r.is_dir as u8])?;
    }
    Ok(())
}

pub fn read_index<R: Read>(r: &mut R, limits: Limits) -> Option<Index> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    let v5 = match &magic {
        b"ORS5" => true,
        b"ORS3" => false,
        _ => return None,
    };
    let built_at = read_varint(r)? as i64;
    let skipped_dirs = read_varint(r)?;
    let (mut truncated, mut limit_reason) = (false, None);
    let mut buf: Vec<u8> = Vec::new();
    if v5 {
        let mut flag = [0u8; 1];
        r.read_exact(&mut flag).ok()?;
        truncated = flag[0] != 0;
        read_str_into(r, &mut buf)?;
        let reason = String::from_utf8_lossy(&buf).into_owned();
        if !reason.is_empty() {
            limit_reason = Some(reason);
        }
    }
    let nroots = read_varint(r)? as usize;
    if nroots > 10_000 {
        return None;
    }
    let mut roots = Vec::with_capacity(nroots);
    for _ in 0..nroots {
        read_str_into(r, &mut buf)?;
        roots.push(String::from_utf8_lossy(&buf).into_owned());
    }
    let mut b = IndexBuilder::new(limits).with_roots(&roots);
    b.idx.built_at = built_at;
    let ndirs = read_varint(r)? as usize;
    for _ in 0..ndirs {
        read_str_into(r, &mut buf)?;
        let m = read_varint(r)? as i64;
        if !b.truncated() {
            // Copy out of the reusable buffer before the next read.
            let dir = String::from_utf8_lossy(&buf).into_owned();
            b.set_dir_mtime(&dir, m);
        }
    }
    let n = read_varint(r)? as usize;
    for _ in 0..n {
        read_str_into(r, &mut buf)?;
        let size = read_varint(r)?;
        let modified = read_varint(r)? as i64;
        let mut flag = [0u8; 1];
        r.read_exact(&mut flag).ok()?;
        if !b.truncated() {
            let path = String::from_utf8_lossy(&buf).into_owned();
            b.push(&path, size, modified, flag[0] != 0);
        }
        // Past the cap we keep draining the stream cheaply without storing,
        // so a too-big old index loads as a partial index, not an OOM.
    }
    let mut idx = b.finish();
    idx.skipped_dirs = skipped_dirs;
    if truncated && !idx.truncated {
        idx.truncated = true;
        idx.limit_reason = limit_reason;
    }
    Some(idx)
}

pub fn index_to_bytes(idx: &Index) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = write_index(idx, &mut out);
    out
}
pub fn index_from_bytes(data: &[u8]) -> Option<Index> {
    read_index(&mut std::io::Cursor::new(data), Limits::default())
}
pub fn index_from_bytes_limited(data: &[u8], limits: Limits) -> Option<Index> {
    read_index(&mut std::io::Cursor::new(data), limits)
}

pub fn save_index(idx: &Index) -> Result<String, String> {
    let dir = data_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let file = dir.join("index.bin");
    let tmp = dir.join("index.bin.tmp");
    {
        let f = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        write_index(idx, &mut w).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
    }
    std::fs::rename(&tmp, &file).map_err(|e| e.to_string())?;
    Ok(file.to_string_lossy().into_owned())
}

#[derive(Deserialize)]
struct LegacyIndex {
    entries: Vec<Entry>,
    #[serde(default)]
    built_at: i64,
    #[serde(default)]
    roots: Vec<String>,
    #[serde(default)]
    skipped_dirs: u64,
}

pub fn load_index_limited(limits: Limits) -> Option<Index> {
    if let Ok(f) = std::fs::File::open(data_dir().join("index.bin")) {
        let mut r = BufReader::with_capacity(1 << 20, f);
        if let Some(idx) = read_index(&mut r, limits) {
            return Some(idx);
        }
    }
    // Legacy JSON index: only if it is not huge (parsing a giant JSON index
    // is itself a memory spike; past the cap, rebuild instead).
    let json_path = data_dir().join("index.json");
    let meta = std::fs::metadata(&json_path).ok()?;
    if meta.len() > 256 * 1024 * 1024 {
        return None;
    }
    let f = std::fs::File::open(&json_path).ok()?;
    let legacy: LegacyIndex = serde_json::from_reader(BufReader::new(f)).ok()?;
    let mut b = IndexBuilder::new(limits).with_roots(&legacy.roots);
    b.idx.built_at = legacy.built_at;
    for e in &legacy.entries {
        if !b.push_entry(e) {
            break;
        }
    }
    let mut idx = b.finish();
    idx.skipped_dirs = legacy.skipped_dirs;
    Some(idx)
}

pub fn load_index() -> Option<Index> {
    load_index_limited(Limits::default())
}

pub fn load_settings() -> Settings {
    let file = data_dir().join("settings.json");
    if let Ok(text) = std::fs::read_to_string(&file) {
        if let Ok(s) = serde_json::from_str::<Settings>(&text) {
            return s;
        }
    }
    Settings::default()
}

pub fn save_settings(s: &Settings) -> Result<(), String> {
    let dir = data_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("settings.json"), text).map_err(|e| e.to_string())
}

// ---- Case-insensitive matching without allocation ----
// v4 cached a lowercase copy of every path; that duplicate is gone.
// ASCII (the vast majority of paths) matches on bytes; non-ASCII falls
// back to a temporary lowercase of that one string only.
fn contains_ci(hay: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if hay.is_ascii() && needle_lower.is_ascii() {
        // Fast path: most paths are already lowercase, and str::contains
        // is a tuned memmem. Only fall back to case-insensitive scanning.
        if hay.contains(needle_lower) {
            return true;
        }
        let (h, n) = (hay.as_bytes(), needle_lower.as_bytes());
        if n.len() > h.len() {
            return false;
        }
        let first = n[0];
        return h[..=h.len() - n.len()].iter().enumerate().any(|(i, b)| {
            b.eq_ignore_ascii_case(&first) && h[i..i + n.len()].eq_ignore_ascii_case(n)
        });
    }
    hay.to_lowercase().contains(needle_lower)
}

fn cmp_ci(a: &str, b: &str) -> std::cmp::Ordering {
    if a.is_ascii() && b.is_ascii() {
        let (a, b) = (a.as_bytes(), b.as_bytes());
        for i in 0..a.len().min(b.len()) {
            let c = a[i].to_ascii_lowercase().cmp(&b[i].to_ascii_lowercase());
            if c != std::cmp::Ordering::Equal {
                return c;
            }
        }
        return a.len().cmp(&b.len());
    }
    a.chars()
        .flat_map(|c| c.to_lowercase())
        .cmp(b.chars().flat_map(|c| c.to_lowercase()))
}

// ---- v8: trigram index + extended query grammar ----
// Grammar: whitespace = AND, `OR`/`|` separates alternatives, `-term` /
// `NOT term` excludes, "quoted phrase", ~fuzzy (subsequence), choseong
// (Hangul initial consonants, e.g. ㅎㄱ), regex:pat or /pat/,
// ext:rs, dir:, path:sub, name:sub, size:>100mb, size:<1gb,
// date:>2026-01-01, date:<2026-12-31, type:image|video|audio|doc|archive|code.

fn trigram_key(b: &[u8]) -> u32 {
    ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32
}

impl Index {
    fn build_trigram(&mut self, budget_bytes: usize) {
        const MAX_POSTINGS: usize = 24_000_000;
        let mut map: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut postings = 0usize;
        let mut keys: Vec<u32> = Vec::with_capacity(96);
        let mut lower: Vec<u8> = Vec::with_capacity(256);
        for i in 0..self.records.len() {
            let path = self.path(i);
            if path.len() < 3 {
                continue;
            }
            // Index every path, including non-ASCII ones: an ASCII file
            // name under a Hangul folder must still be found through the
            // trigram index (v8 skipped such paths entirely, so the
            // candidate narrowing silently dropped those files).
            // ASCII-lowercase the bytes; multibyte sequences pass through
            // unchanged and simply never match an ASCII token's trigrams.
            lower.clear();
            lower.extend(path.bytes().map(|b| b.to_ascii_lowercase()));
            keys.clear();
            // Trigrams per path component (a token never spans '/').
            for comp in lower.split(|b| *b == b'/') {
                if comp.len() >= 3 {
                    for w in comp.windows(3) {
                        keys.push(trigram_key(w));
                    }
                }
            }
            keys.sort_unstable();
            keys.dedup();
            postings += keys.len();
            if postings > MAX_POSTINGS {
                self.trigram.clear();
                self.trigram_postings = 0;
                self.trigram_bytes = 0;
                return;
            }
            for k in &keys {
                map.entry(*k).or_default().push(i as u32);
            }
        }
        // Delta-varint compress; abandon if over the memory budget so the
        // index cap stays honest (parallel scan remains the fallback).
        let mut compressed: HashMap<u32, Vec<u8>> = HashMap::with_capacity(map.len());
        let mut bytes = 0usize;
        for (k, ids) in map {
            let mut enc = Vec::with_capacity(ids.len());
            let mut prev = 0u32;
            for id in ids {
                let mut d = id - prev;
                prev = id;
                loop {
                    let b = (d & 0x7f) as u8;
                    d >>= 7;
                    if d == 0 {
                        enc.push(b);
                        break;
                    }
                    enc.push(b | 0x80);
                }
            }
            bytes += enc.len() + 64;
            if bytes > budget_bytes {
                self.trigram.clear();
                self.trigram_postings = 0;
                self.trigram_bytes = 0;
                return;
            }
            compressed.insert(k, enc);
        }
        self.trigram_postings = postings;
        self.trigram_bytes = bytes;
        self.trigram = compressed;
    }

    /// Candidate record ids for an ASCII substring token (len>=3), or None
    /// when the trigram index cannot narrow it.
    fn trigram_candidates(&self, token_lower: &str) -> Option<Vec<u32>> {
        // A token containing '/' can match across path components, but
        // the index only holds per-component trigrams — narrowing on it
        // returned an empty candidate set (v8: "src/main" found nothing).
        // Fall back to a full scan for such tokens.
        if self.trigram.is_empty()
            || !token_lower.is_ascii()
            || token_lower.len() < 3
            || token_lower.contains('/')
        {
            return None;
        }
        let b = token_lower.as_bytes();
        let mut lists: Vec<Vec<u32>> = Vec::new();
        for w in b.windows(3) {
            match self.trigram.get(&trigram_key(w)) {
                Some(enc) => {
                    let mut ids = Vec::new();
                    let (mut cur, mut shift, mut acc) = (0u32, 0u32, 0u32);
                    for byte in enc {
                        acc |= ((byte & 0x7f) as u32) << shift;
                        if byte & 0x80 == 0 {
                            cur += acc;
                            ids.push(cur);
                            acc = 0;
                            shift = 0;
                        } else {
                            shift += 7;
                        }
                    }
                    lists.push(ids);
                }
                None => return Some(Vec::new()),
            }
        }
        lists.sort_by_key(|l| l.len());
        let (first, rest) = lists.split_first()?;
        Some(
            first
                .iter()
                .copied()
                .filter(|id| rest.iter().all(|l| l.binary_search(id).is_ok()))
                .collect(),
        )
    }
}

#[derive(Clone, Debug)]
enum Term {
    Plain(String),
    Fuzzy(String),
    Choseong(String),
    Regex(regex::Regex),
}

/// One OR alternative: its own terms AND its own filters. v8 kept the
/// filters global to the whole query, so `ext:rs OR ext:py` silently
/// kept only the last filter and `type:image OR type:video` only video.
#[derive(Clone, Debug, Default)]
struct QueryGroup {
    terms: Vec<Term>,
    exts: Vec<String>,
    dir_only: bool,
    path_subs: Vec<String>,
    name_subs: Vec<String>,
    size_min: Option<u64>,
    size_max: Option<u64>,
    date_min: Option<i64>,
    date_max: Option<i64>,
    type_exts: Vec<&'static str>,
}

#[derive(Clone, Debug, Default)]
struct ParsedQuery {
    groups: Vec<QueryGroup>,
    /// Each negative is a one-condition group; matching it excludes.
    /// This makes `-ext:rs` / `NOT type:image` work, not just `-term`.
    negatives: Vec<QueryGroup>,
}

const TYPE_IMAGE: &[&str] = &[
    "jpg", "jpeg", "png", "gif", "webp", "bmp", "svg", "avif", "tiff", "tif", "heic", "heif",
];
const TYPE_VIDEO: &[&str] = &[
    "mp4", "mkv", "avi", "mov", "webm", "wmv", "flv", "m4v", "ts", "mpeg", "mpg",
];
const TYPE_AUDIO: &[&str] = &[
    "mp3", "flac", "ogg", "opus", "wav", "m4a", "aac", "wma", "ape", "mid", "midi",
];
const TYPE_DOC: &[&str] = &[
    "pdf", "doc", "docx", "odt", "xls", "xlsx", "ppt", "pptx", "txt", "md", "epub", "hwp", "rtf",
    "csv",
];
const TYPE_ARCHIVE: &[&str] = &[
    "zip", "tar", "gz", "tgz", "bz2", "xz", "zst", "7z", "rar", "iso", "deb", "rpm",
];
/// Code only — v8 aliased SOURCE_EXTS, so type:code also matched
/// txt/md/log/csv documents.
const TYPE_CODE: &[&str] = &[
    "rs", "js", "ts", "tsx", "jsx", "py", "go", "java", "c", "h", "cpp", "hpp", "cs", "rb", "php",
    "html", "css", "scss", "sh", "sql", "kt", "swift", "lua", "pl",
];

fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim().to_lowercase();
    let (num, mult) = if let Some(v) = s.strip_suffix("tb") {
        (v, 1u64 << 40)
    } else if let Some(v) = s.strip_suffix("gb") {
        (v, 1u64 << 30)
    } else if let Some(v) = s.strip_suffix("mb") {
        (v, 1u64 << 20)
    } else if let Some(v) = s.strip_suffix("kb") {
        (v, 1u64 << 10)
    } else if let Some(v) = s.strip_suffix('t') {
        (v, 1u64 << 40)
    } else if let Some(v) = s.strip_suffix('g') {
        (v, 1u64 << 30)
    } else if let Some(v) = s.strip_suffix('m') {
        (v, 1u64 << 20)
    } else if let Some(v) = s.strip_suffix('k') {
        (v, 1u64 << 10)
    } else if let Some(v) = s.strip_suffix('b') {
        (v, 1)
    } else {
        (s.as_str(), 1)
    };
    num.trim()
        .parse::<f64>()
        .ok()
        .map(|v| (v * mult as f64) as u64)
}

/// Days since epoch for a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Epoch of local midnight for a civil date. v8 used UTC midnight, so
/// in Korea (UTC+9) `date:2026-01-01` missed files modified that
/// morning local time. Falls back to UTC if mktime fails.
fn local_midnight(y: i64, m: i64, d: i64) -> i64 {
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        tm.tm_year = (y - 1900) as libc::c_int;
        tm.tm_mon = (m - 1) as libc::c_int;
        tm.tm_mday = d as libc::c_int;
        tm.tm_isdst = -1;
        let t = libc::mktime(&mut tm);
        if t >= 0 {
            return t as i64;
        }
    }
    days_from_civil(y, m, d) * 86400
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parse `YYYY`, `YYYY-MM` or `YYYY-MM-DD` into [start, end) local-time
/// epoch bounds at that precision, so `date:2026` means the whole year
/// and `date:2026-06` the whole month. Invalid dates return None.
fn parse_date_range(s: &str) -> Option<(i64, i64)> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() > 3 || parts.iter().any(|p| p.is_empty()) {
        return None;
    }
    let y: i64 = parts[0].parse().ok()?;
    if !(1970..=2100).contains(&y) {
        return None;
    }
    let m: i64 = if parts.len() >= 2 {
        parts[1].parse().ok()?
    } else {
        1
    };
    if !(1..=12).contains(&m) {
        return None;
    }
    let d: i64 = if parts.len() >= 3 {
        parts[2].parse().ok()?
    } else {
        1
    };
    if d < 1 || d > days_in_month(y, m) {
        return None;
    }
    let start = local_midnight(y, m, d);
    let end = match parts.len() {
        1 => local_midnight(y + 1, 1, 1),
        2 => {
            if m == 12 {
                local_midnight(y + 1, 1, 1)
            } else {
                local_midnight(y, m + 1, 1)
            }
        }
        _ => {
            if d < days_in_month(y, m) {
                local_midnight(y, m, d + 1)
            } else if m < 12 {
                local_midnight(y, m + 1, 1)
            } else {
                local_midnight(y + 1, 1, 1)
            }
        }
    };
    Some((start, end))
}

fn is_choseong_token(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('\u{3131}'..='\u{314e}').contains(&c))
}

const CHOSEONG: &[char] = &[
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ',
    'ㅌ', 'ㅍ', 'ㅎ',
];

fn choseong_of(s: &str) -> String {
    s.chars()
        .filter_map(|c| {
            let code = c as u32;
            if (0xac00..=0xd7a3).contains(&code) {
                Some(CHOSEONG[((code - 0xac00) / 588) as usize])
            } else {
                None
            }
        })
        .collect()
}

fn fuzzy_match(name_lower: &str, needle: &str) -> bool {
    let mut it = name_lower.chars();
    needle.chars().all(|nc| it.by_ref().any(|hc| hc == nc))
}

fn tokenize_query(q: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote = false;
    for c in q.chars() {
        match c {
            '"' => in_quote = !in_quote,
            c if c.is_whitespace() && !in_quote => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            // `a|b` is an OR too, not only spaced `a | b` (v8 treated
            // the attached form as one literal token and found nothing).
            // Keep '|' literal inside quotes, regex: patterns, /pat/,
            // and type:/ext: value lists (handled by the parser).
            '|' if !in_quote
                && !cur.starts_with("regex:")
                && !cur.starts_with('/')
                && !cur.to_lowercase().starts_with("type:")
                && !cur.to_lowercase().starts_with("ext:") =>
            {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.push("|".to_string());
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn make_term(tok: &str) -> Result<Term, String> {
    if let Some(p) = tok.strip_prefix("regex:") {
        return regex::RegexBuilder::new(p)
            .case_insensitive(true)
            .size_limit(1 << 20)
            .build()
            .map(Term::Regex)
            .map_err(|e| format!("regex: {e}"));
    }
    if tok.len() > 2 && tok.starts_with('/') && tok.ends_with('/') {
        return regex::RegexBuilder::new(&tok[1..tok.len() - 1])
            .case_insensitive(true)
            .size_limit(1 << 20)
            .build()
            .map(Term::Regex)
            .map_err(|e| format!("regex: {e}"));
    }
    if let Some(f) = tok.strip_prefix('~') {
        return Ok(Term::Fuzzy(f.to_lowercase()));
    }
    if is_choseong_token(tok) {
        return Ok(Term::Choseong(tok.to_string()));
    }
    Ok(Term::Plain(tok.to_lowercase()))
}

fn type_exts_for(v: &str) -> Option<&'static [&'static str]> {
    match v {
        "image" | "img" | "photo" => Some(TYPE_IMAGE),
        "video" | "movie" => Some(TYPE_VIDEO),
        "audio" | "music" => Some(TYPE_AUDIO),
        "doc" | "document" => Some(TYPE_DOC),
        "archive" | "zip" => Some(TYPE_ARCHIVE),
        "code" | "source" => Some(TYPE_CODE),
        _ => None,
    }
}

/// Apply one token to a group. Returns Ok(true) when the token was a
/// filter (consumed), Ok(false) when it is a plain/fuzzy/regex term.
/// Invalid filter values are an error: v8 silently ignored them, so
/// `size:>abc` / `type:unknown` returned the whole index.
fn apply_filter(g: &mut QueryGroup, tok: &str) -> Result<bool, String> {
    let lower = tok.to_lowercase();
    if let Some(e) = lower.strip_prefix("ext:") {
        // ext:rs|py is a union.
        let mut any = false;
        for part in e.split('|') {
            let part = part.trim().trim_start_matches('.');
            if !part.is_empty() {
                g.exts.push(part.to_string());
                any = true;
            }
        }
        if !any {
            return Err("ext: needs an extension, e.g. ext:rs".into());
        }
        return Ok(true);
    }
    if lower == "dir:" || lower == "folder:" {
        g.dir_only = true;
        return Ok(true);
    }
    if let Some(v) = lower.strip_prefix("dir:").or_else(|| lower.strip_prefix("folder:")) {
        // dir:src = folders whose name contains src (v8 matched nothing).
        if v.is_empty() {
            return Err("dir: needs a name, e.g. dir:src".into());
        }
        g.dir_only = true;
        g.name_subs.push(v.to_string());
        return Ok(true);
    }
    if let Some(v) = lower.strip_prefix("path:") {
        if v.is_empty() {
            return Err("path: needs text, e.g. path:docs".into());
        }
        g.path_subs.push(v.to_string());
        return Ok(true);
    }
    if let Some(v) = lower.strip_prefix("name:") {
        if v.is_empty() {
            return Err("name: needs text, e.g. name:main".into());
        }
        g.name_subs.push(v.to_string());
        return Ok(true);
    }
    if let Some(v) = lower.strip_prefix("size:") {
        let bad = || format!("size: invalid value '{v}' (e.g. size:>100mb, size:<1gb)");
        let (min, max) = if let Some(n) = v.strip_prefix(">=") {
            (Some(parse_size(n).ok_or_else(bad)?), None)
        } else if let Some(n) = v.strip_prefix('>') {
            (Some(parse_size(n).ok_or_else(bad)?.saturating_add(1)), None)
        } else if let Some(n) = v.strip_prefix("<=") {
            (None, Some(parse_size(n).ok_or_else(bad)?))
        } else if let Some(n) = v.strip_prefix('<') {
            (None, Some(parse_size(n).ok_or_else(bad)?.saturating_sub(1)))
        } else {
            let n = parse_size(v).ok_or_else(bad)?;
            (Some(n), Some(n))
        };
        if let Some(n) = min {
            g.size_min = Some(g.size_min.map_or(n, |old| old.max(n)));
        }
        if let Some(n) = max {
            g.size_max = Some(g.size_max.map_or(n, |old| old.min(n)));
        }
        return Ok(true);
    }
    if let Some(v) = lower.strip_prefix("date:") {
        let bad = || format!("date: invalid value '{v}' (e.g. date:>2026-01-01)");
        let (op, rest) = if let Some(r) = v.strip_prefix(">=") {
            (">=", r)
        } else if let Some(r) = v.strip_prefix("<=") {
            ("<=", r)
        } else if let Some(r) = v.strip_prefix('>') {
            (">", r)
        } else if let Some(r) = v.strip_prefix('<') {
            ("<", r)
        } else {
            ("=", v)
        };
        let (start, end) = parse_date_range(rest).ok_or_else(bad)?;
        let (min, max) = match op {
            ">=" => (Some(start), None),
            ">" => (Some(end), None),
            "<=" => (None, Some(end - 1)),
            "<" => (None, Some(start - 1)),
            _ => (Some(start), Some(end - 1)),
        };
        if let Some(n) = min {
            g.date_min = Some(g.date_min.map_or(n, |old| old.max(n)));
        }
        if let Some(n) = max {
            g.date_max = Some(g.date_max.map_or(n, |old| old.min(n)));
        }
        return Ok(true);
    }
    if let Some(v) = lower.strip_prefix("type:") {
        // type:image|video is a union.
        for part in v.split('|') {
            match part.trim() {
                "folder" | "dir" => g.dir_only = true,
                other => match type_exts_for(other) {
                    Some(exts) => g.type_exts.extend_from_slice(exts),
                    None => {
                        return Err(format!(
                            "type: unknown '{other}' (image|video|audio|doc|archive|code|folder)"
                        ))
                    }
                },
            }
        }
        return Ok(true);
    }
    Ok(false)
}

fn parse_query(query: &str) -> Result<ParsedQuery, String> {
    let mut pq = ParsedQuery {
        groups: vec![QueryGroup::default()],
        negatives: Vec::new(),
    };
    let mut negate_next = false;
    for raw in tokenize_query(query.trim()) {
        let tok = raw.as_str();
        if tok == "OR" || tok == "|" {
            pq.groups.push(QueryGroup::default());
            continue;
        }
        if tok == "NOT" {
            negate_next = true;
            continue;
        }
        let (neg, tok) = if let Some(t) = tok.strip_prefix('-') {
            if t.is_empty() {
                (false, tok)
            } else {
                (true, t)
            }
        } else {
            (negate_next, tok)
        };
        negate_next = false;
        if neg {
            // -term and -filter alike become a one-condition group.
            let mut g = QueryGroup::default();
            if !apply_filter(&mut g, tok)? {
                g.terms.push(make_term(tok)?);
            }
            pq.negatives.push(g);
        } else {
            let g = pq.groups.last_mut().expect("at least one group");
            if !apply_filter(g, tok)? {
                g.terms.push(make_term(tok)?);
            }
        }
    }
    // Empty OR alternatives match everything; v8 kept them, so a
    // trailing/leading/double OR returned the whole index.
    if pq.groups.len() > 1 {
        pq.groups.retain(|g| {
            !g.terms.is_empty()
                || !g.exts.is_empty()
                || g.dir_only
                || !g.path_subs.is_empty()
                || !g.name_subs.is_empty()
                || g.size_min.is_some()
                || g.size_max.is_some()
                || g.date_min.is_some()
                || g.date_max.is_some()
                || !g.type_exts.is_empty()
        });
        if pq.groups.is_empty() {
            pq.groups.push(QueryGroup::default());
        }
    }
    Ok(pq)
}

fn term_matches(idx: &Index, i: usize, term: &Term) -> bool {
    match term {
        Term::Plain(t) => contains_ci(idx.path(i), t),
        Term::Fuzzy(t) => fuzzy_match(&idx.name(i).to_lowercase(), t),
        Term::Choseong(t) => choseong_of(idx.name(i)).contains(t.as_str()),
        Term::Regex(re) => re.is_match(idx.name(i)),
    }
}

fn group_matches(idx: &Index, i: usize, g: &QueryGroup) -> bool {
    let r = &idx.records[i];
    if g.dir_only && !r.is_dir {
        return false;
    }
    if !g.exts.is_empty() {
        let e = ext_of_name(idx.name(i));
        if !g.exts.iter().any(|x| e.eq_ignore_ascii_case(x)) {
            return false;
        }
    }
    if !g.type_exts.is_empty() {
        let e = ext_of_name(idx.name(i)).to_lowercase();
        if r.is_dir || !g.type_exts.contains(&e.as_str()) {
            return false;
        }
    }
    // path: matches the whole path (v8 matched only the parent dir,
    // so path:main.rs found nothing).
    if g.path_subs.iter().any(|p| !contains_ci(idx.path(i), p)) {
        return false;
    }
    if g.name_subs.iter().any(|n| !contains_ci(idx.name(i), n)) {
        return false;
    }
    if g.size_min.map(|m| r.size < m).unwrap_or(false) {
        return false;
    }
    if g.size_max.map(|m| r.size > m).unwrap_or(false) {
        return false;
    }
    if g.date_min.map(|m| (r.modified as i64) < m).unwrap_or(false) {
        return false;
    }
    if g.date_max.map(|m| (r.modified as i64) > m).unwrap_or(false) {
        return false;
    }
    g.terms.iter().all(|t| term_matches(idx, i, t))
}

fn query_matches(idx: &Index, i: usize, pq: &ParsedQuery) -> bool {
    if pq.negatives.iter().any(|g| group_matches(idx, i, g)) {
        return false;
    }
    pq.groups.iter().any(|g| group_matches(idx, i, g))
}

pub fn search_name_checked(
    idx: &Index,
    query: &str,
    sort: &str,
    desc: bool,
    limit: usize,
) -> Result<SearchResult<Entry>, String> {
    let start = Instant::now();
    let pq = parse_query(query)?;
    // Trigram narrowing: for each OR group take the smallest candidate
    // set among its plain ASCII tokens (v8 took the first token of a
    // single group only, so OR queries always full-scanned and a common
    // first token like "file" narrowed nothing). If every group can be
    // narrowed, search the union; otherwise full-scan.
    let candidates: Option<Vec<u32>> = {
        let mut union: Vec<u32> = Vec::new();
        let mut all_narrowed = true;
        for g in &pq.groups {
            let best = g
                .terms
                .iter()
                .filter_map(|t| match t {
                    Term::Plain(p) => idx.trigram_candidates(p),
                    _ => None,
                })
                .min_by_key(|c| c.len());
            match best {
                Some(c) => union.extend(c),
                None => {
                    all_narrowed = false;
                    break;
                }
            }
        }
        if all_narrowed {
            union.sort_unstable();
            union.dedup();
            Some(union)
        } else {
            None
        }
    };
    let n = idx.records.len();
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(8);
    let mut hits: Vec<u32> = match candidates {
        Some(cands) => cands
            .into_iter()
            .filter(|&i| query_matches(idx, i as usize, &pq))
            .collect(),
        None if n < 20_000 || threads <= 1 => (0..n)
            .filter(|&i| query_matches(idx, i, &pq))
            .map(|i| i as u32)
            .collect(),
        None => {
            let chunk = n.div_ceil(threads);
            std::thread::scope(|sc| {
                let handles: Vec<_> = (0..threads)
                    .map(|ci| {
                        let pq = &pq;
                        sc.spawn(move || {
                            let lo = ci * chunk;
                            let hi = ((ci + 1) * chunk).min(n);
                            (lo..hi)
                                .filter(|&i| query_matches(idx, i, pq))
                                .map(|i| i as u32)
                                .collect::<Vec<u32>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap_or_default())
                    .collect()
            })
        }
    };
    let total = hits.len();
    // v8 frecency ranking: recently/frequently opened first.
    let usage = if sort == "rank" {
        load_usage()
    } else {
        HashMap::new()
    };
    let now = now_secs();
    let cmp = |a: &u32, b: &u32| {
        let (ia, ib) = (*a as usize, *b as usize);
        let c = match sort {
            "size" => idx.records[ia].size.cmp(&idx.records[ib].size),
            "date" => idx.records[ia].modified.cmp(&idx.records[ib].modified),
            "path" => cmp_ci(idx.path(ia), idx.path(ib)),
            "rank" => {
                let sa = usage.get(idx.path(ia)).map(|u| u.score(now)).unwrap_or(0.0);
                let sb = usage.get(idx.path(ib)).map(|u| u.score(now)).unwrap_or(0.0);
                sa.partial_cmp(&sb)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| cmp_ci(idx.name(ia), idx.name(ib)))
            }
            _ => {
                cmp_ci(idx.name(ia), idx.name(ib)).then_with(|| cmp_ci(idx.path(ia), idx.path(ib)))
            }
        };
        if desc {
            c.reverse()
        } else {
            c
        }
    };
    if sort == "rank" && !desc {
        // Rank is most-useful-first by default.
        hits.sort_by(|a, b| cmp(b, a));
        hits.truncate(limit.max(1));
    } else {
        if hits.len() > limit && limit > 0 {
            hits.select_nth_unstable_by(limit - 1, cmp);
            hits.truncate(limit);
        }
        hits.sort_by(cmp);
    }
    Ok(SearchResult {
        truncated: total > hits.len(),
        items: hits.into_iter().map(|i| idx.entry(i as usize)).collect(),
        total,
        elapsed_ms: start.elapsed().as_millis() as u64,
    })
}

pub fn search_name(
    idx: &Index,
    query: &str,
    sort: &str,
    desc: bool,
    limit: usize,
) -> SearchResult<Entry> {
    search_name_checked(idx, query, sort, desc, limit).unwrap_or(SearchResult {
        items: vec![],
        total: 0,
        elapsed_ms: 0,
        truncated: false,
    })
}

fn ext_of_name(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if i + 1 < name.len() => &name[i + 1..],
        _ => "",
    }
}

/// Content search over already-indexed files, streamed line by line with a
/// reusable buffer (v4 read each whole file and lowercased every line).
/// Files over `max_file_bytes` are skipped, scanning stops once `limit`
/// hits are found, and per-file hits are capped so one file cannot flood
/// the result set.
pub fn search_content_indexed_limited(
    idx: &Index,
    query: &str,
    exts: &[String],
    case_sensitive: bool,
    use_regex: bool,
    limit: usize,
    max_file_bytes: u64,
) -> Result<SearchResult<ContentHit>, String> {
    let start = Instant::now();
    if query.is_empty() || limit == 0 {
        return Ok(SearchResult {
            items: vec![],
            total: 0,
            elapsed_ms: 0,
            truncated: false,
        });
    }
    let re = if use_regex {
        Some(
            regex::RegexBuilder::new(query)
                .case_insensitive(!case_sensitive)
                .size_limit(1 << 20)
                .build()
                .map_err(|e| format!("regex: {e}"))?,
        )
    } else {
        None
    };
    let ext_set: HashSet<String> = if exts.is_empty() {
        SOURCE_EXTS
            .iter()
            .chain(DOC_EXTS.iter())
            .map(|s| s.to_string())
            .collect()
    } else {
        exts.iter()
            .map(|e| e.trim().trim_start_matches('.').to_lowercase())
            .collect()
    };
    let needle_lower = query.to_lowercase();
    let found = AtomicUsize::new(0);
    let n = idx.records.len();
    // Documents (PDF/office) are routinely larger than the source-file
    // cap; v8 applied the 1 MB source cap to them too, so most real
    // PDFs were silently skipped by body search. Extracted text is
    // still capped, so a larger file cap is safe.
    let doc_cap_bytes = max_file_bytes
        .saturating_mul(32)
        .clamp(8 * 1024 * 1024, 256 * 1024 * 1024);

    let scan_range = |lo: usize, hi: usize| -> Vec<ContentHit> {
        let mut hits: Vec<ContentHit> = Vec::new();
        let mut line_buf: Vec<u8> = Vec::with_capacity(4096);
        for i in lo..hi {
            if found.load(Ordering::Relaxed) >= limit {
                break;
            }
            let r = &idx.records[i];
            if r.is_dir {
                continue;
            }
            let ext_lower = ext_of_name(idx.name(i)).to_lowercase();
            let is_doc = DOC_EXTS.contains(&ext_lower.as_str());
            if r.size > if is_doc { doc_cap_bytes } else { max_file_bytes } {
                continue;
            }
            if !ext_set.contains(&ext_lower) {
                continue;
            }
            let path = idx.path(i);
            // v8 document body search (PDF/office via installed tools).
            if is_doc {
                if let Some(text) = extract_document_text(path, max_file_bytes as usize * 4) {
                    let mut file_hits = 0usize;
                    for (ln, line) in text.lines().enumerate() {
                        if found.load(Ordering::Relaxed) >= limit || file_hits >= 50 {
                            break;
                        }
                        let hit = match &re {
                            Some(re) => re.is_match(line),
                            None if case_sensitive => line.contains(query),
                            None => contains_ci(line, &needle_lower),
                        };
                        if hit {
                            file_hits += 1;
                            found.fetch_add(1, Ordering::Relaxed);
                            let mut t = line.trim().to_string();
                            if t.chars().count() > 240 {
                                t = t.chars().take(240).collect::<String>() + "…";
                            }
                            hits.push(ContentHit {
                                path: path.to_string(),
                                line: ln as u64 + 1,
                                text: t,
                            });
                        }
                    }
                }
                continue;
            }
            let Ok(file) = std::fs::File::open(path) else {
                continue;
            };
            // Re-check the real size: the index may be stale.
            if file.metadata().map(|m| m.len()).unwrap_or(u64::MAX) > max_file_bytes {
                continue;
            }
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            if reader
                .fill_buf()
                .map(|b| b.iter().take(8192).any(|x| *x == 0))
                .unwrap_or(true)
            {
                continue; // binary or unreadable
            }
            let mut lineno = 0u64;
            let mut file_hits = 0usize;
            loop {
                if found.load(Ordering::Relaxed) >= limit || file_hits >= 50 {
                    break;
                }
                line_buf.clear();
                match reader.read_until(b'\n', &mut line_buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                lineno += 1;
                let line = String::from_utf8_lossy(&line_buf);
                let hit = match &re {
                    Some(re) => re.is_match(&line),
                    None if case_sensitive => line.contains(query),
                    None => contains_ci(&line, &needle_lower),
                };
                if hit {
                    file_hits += 1;
                    found.fetch_add(1, Ordering::Relaxed);
                    let mut t = line.trim().to_string();
                    if t.chars().count() > 240 {
                        t = t.chars().take(240).collect::<String>() + "…";
                    }
                    hits.push(ContentHit {
                        path: path.to_string(),
                        line: lineno,
                        text: t,
                    });
                }
            }
        }
        hits
    };

    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(8);
    let mut hits: Vec<ContentHit> = if n < 2_000 || threads <= 1 {
        scan_range(0, n)
    } else {
        let chunk = n.div_ceil(threads);
        std::thread::scope(|sc| {
            let handles: Vec<_> = (0..threads)
                .map(|ci| {
                    let scan_range = &scan_range;
                    sc.spawn(move || scan_range(ci * chunk, ((ci + 1) * chunk).min(n)))
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect()
        })
    };
    let total_found = found.load(Ordering::Relaxed);
    hits.sort_by(|a, b| a.path.cmp(&b.path).then(a.line.cmp(&b.line)));
    let truncated = total_found >= limit || hits.len() > limit;
    hits.truncate(limit);
    Ok(SearchResult {
        // When scanning stopped early the true total is unknown; report the
        // found count as a floor and flag truncation instead of scanning on.
        total: total_found.max(hits.len()),
        truncated,
        items: hits,
        elapsed_ms: start.elapsed().as_millis() as u64,
    })
}

pub fn search_content_indexed(
    idx: &Index,
    query: &str,
    exts: &[String],
    case_sensitive: bool,
    use_regex: bool,
    limit: usize,
) -> Result<SearchResult<ContentHit>, String> {
    search_content_indexed_limited(
        idx,
        query,
        exts,
        case_sensitive,
        use_regex,
        limit,
        DEFAULT_MAX_CONTENT_FILE_KB * 1024,
    )
}

/// Grep-style content search under roots (compat: builds a capped throwaway
/// index, then uses the indexed search).
pub fn search_content(
    roots: &[String],
    query: &str,
    exts: &[String],
    case_sensitive: bool,
    use_regex: bool,
    excludes: &[String],
    limit: usize,
) -> Result<SearchResult<ContentHit>, String> {
    let idx = build_index(roots, excludes);
    search_content_indexed(&idx, query, exts, case_sensitive, use_regex, limit)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedResult {
    pub name: SearchResult<Entry>,
    pub content: SearchResult<ContentHit>,
    pub elapsed_ms: u64,
}

/// One query, both result kinds (name first in the UI).
/// mode: "all" | "name" | "source".
/// Refuses to run when the index or the process RSS is over the cap, with
/// guidance, instead of pushing the machine into OOM.
#[allow(clippy::too_many_arguments)]
pub fn search_all_limited(
    idx: &Index,
    query: &str,
    mode: &str,
    sort: &str,
    desc: bool,
    exts: &[String],
    case_sensitive: bool,
    use_regex: bool,
    limit: usize,
    memory_limit_bytes: u64,
    max_content_file_bytes: u64,
) -> Result<UnifiedResult, String> {
    let idx_bytes = idx.approx_memory_bytes();
    if idx_bytes > memory_limit_bytes {
        return Err(format!(
            "index memory {} MB exceeds the {} MB limit — search stopped. Narrow the index roots, add excludes, or raise the memory limit in Settings, then rebuild the index.",
            idx_bytes / 1048576,
            memory_limit_bytes / 1048576
        ));
    }
    let rss = process_rss_bytes();
    // Allowance above the index cap for the app/runtime baseline.
    if rss > memory_limit_bytes + 256 * 1024 * 1024 {
        return Err(format!(
            "process memory {} MB exceeds the {} MB limit (+256 MB app allowance) — search stopped. Rebuild the index with narrower roots or raise the memory limit in Settings.",
            rss / 1048576,
            memory_limit_bytes / 1048576
        ));
    }
    let start = Instant::now();
    let empty_name = SearchResult {
        items: vec![],
        total: 0,
        elapsed_ms: 0,
        truncated: false,
    };
    let empty_content = SearchResult {
        items: vec![],
        total: 0,
        elapsed_ms: 0,
        truncated: false,
    };
    let name = if mode == "source" {
        empty_name
    } else {
        search_name(idx, query, sort, desc, limit)
    };
    let content = if mode == "name" {
        empty_content
    } else {
        search_content_indexed_limited(
            idx,
            query,
            exts,
            case_sensitive,
            use_regex,
            limit,
            max_content_file_bytes,
        )?
    };
    Ok(UnifiedResult {
        name,
        content,
        elapsed_ms: start.elapsed().as_millis() as u64,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn search_all(
    idx: &Index,
    query: &str,
    mode: &str,
    sort: &str,
    desc: bool,
    exts: &[String],
    case_sensitive: bool,
    use_regex: bool,
    limit: usize,
) -> Result<UnifiedResult, String> {
    search_all_limited(
        idx,
        query,
        mode,
        sort,
        desc,
        exts,
        case_sensitive,
        use_regex,
        limit,
        DEFAULT_MEMORY_LIMIT_MB * 1024 * 1024,
        DEFAULT_MAX_CONTENT_FILE_KB * 1024,
    )
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RefreshStats {
    pub reused_dirs: u64,
    pub rescanned_dirs: u64,
}

/// Incremental refresh under `limits`: directories whose mtime is unchanged
/// reuse their old child records (copied slice-to-arena, no String clones);
/// only changed directories are re-read.
pub fn refresh_index_limited(
    old: &Index,
    roots: &[String],
    excludes: &[String],
    limits: Limits,
) -> (Index, RefreshStats) {
    let roots = normalize_roots(roots);
    let ctx = WalkCtx::new(&roots, excludes);
    // Group old records by parent dir via a sorted u32 index (4 B/entry),
    // instead of a HashMap of Vecs with an allocation per directory.
    let mut order: Vec<u32> = (0..old.records.len() as u32).collect();
    order.sort_by(|a, b| {
        old.dir(*a as usize)
            .cmp(old.dir(*b as usize))
            .then_with(|| old.path(*a as usize).cmp(old.path(*b as usize)))
    });
    let children_of = |dir: &str| -> &[u32] {
        let lo = order.partition_point(|&i| old.dir(i as usize) < dir);
        let hi = order.partition_point(|&i| old.dir(i as usize) <= dir);
        &order[lo..hi]
    };
    // Re-stat every old record in parallel up front: reused-dir records
    // need fresh size/mtime (edits don't touch the parent dir mtime),
    // and 200k+ serial stats would dominate the refresh.
    #[derive(Clone, Copy)]
    struct FreshMeta {
        size: u64,
        modified: i32,
        is_dir: bool,
        exists: bool,
    }
    let stat_one = |i: usize| -> FreshMeta {
        match std::fs::symlink_metadata(old.path(i)) {
            Ok(m) => FreshMeta {
                size: m.len(),
                modified: m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs().min(i32::MAX as u64) as i32)
                    .unwrap_or(0),
                is_dir: m.file_type().is_dir(),
                exists: true,
            },
            Err(_) => FreshMeta {
                size: 0,
                modified: 0,
                is_dir: false,
                exists: false,
            },
        }
    };
    let n_old = old.records.len();
    let fresh: Vec<FreshMeta> = {
        let threads = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(4)
            .min(8);
        if n_old < 20_000 || threads <= 1 {
            (0..n_old).map(&stat_one).collect()
        } else {
            let chunk = n_old.div_ceil(threads);
            std::thread::scope(|sc| {
                let handles: Vec<_> = (0..threads)
                    .map(|ci| {
                        let stat_one = &stat_one;
                        sc.spawn(move || {
                            let lo = ci * chunk;
                            let hi = ((ci + 1) * chunk).min(n_old);
                            (lo..hi).map(stat_one).collect::<Vec<FreshMeta>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap_or_default())
                    .collect()
            })
        }
    };

    let mut b = IndexBuilder::new(limits).with_roots(&roots);
    b.reserve(old.paths.len(), old.records.len());
    let mut stats = RefreshStats::default();
    let mut skipped = 0u64;
    'outer: for root in &roots {
        let rp = PathBuf::from(root);
        if !rp.is_dir() {
            continue;
        }
        let mut stack = vec![rp];
        while let Some(dir) = stack.pop() {
            if b.truncated() {
                break 'outer;
            }
            let dir_s = dir.to_string_lossy().into_owned();
            let mtime = dir_mtime_nanos(&dir);
            b.set_dir_mtime(&dir_s, mtime);
            let unchanged = mtime != 0 && old.dir_mtime(&dir_s) == Some(mtime);
            if unchanged {
                let kids = children_of(&dir_s);
                if !kids.is_empty() || old.dir_mtime(&dir_s).is_some() {
                    stats.reused_dirs += 1;
                    for &ki in kids {
                        let i = ki as usize;
                        // Editing a file does not change its parent
                        // dir's mtime, so reused records use the fresh
                        // parallel stat above or size/date stay stale
                        // forever (v8 kept the old size after edits).
                        // Add/delete/rename do change the dir mtime
                        // (now nanosecond resolution) and rescan above.
                        let meta = fresh[i];
                        if !meta.exists {
                            continue; // vanished since indexing
                        }
                        let is_dir = meta.is_dir;
                        if !b.push(old.path(i), meta.size, meta.modified as i64, is_dir) {
                            break 'outer;
                        }
                        if is_dir && ctx.descend(Path::new(old.path(i)), old.name(i)) {
                            stack.push(PathBuf::from(old.path(i)));
                        }
                    }
                    continue;
                }
            }
            stats.rescanned_dirs += 1;
            let rd = match std::fs::read_dir(&dir) {
                Ok(r) => r,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            for ent in rd.flatten() {
                let Ok(ft) = ent.file_type() else { continue };
                let name = ent.file_name().to_string_lossy().into_owned();
                let path = ent.path();
                let (size, modified) = entry_meta(&ent);
                if !b.push(&path.to_string_lossy(), size, modified, ft.is_dir()) {
                    break 'outer;
                }
                if ft.is_dir() && ctx.descend(&path, &name) {
                    stack.push(path);
                }
            }
        }
    }
    let mut idx = b.finish();
    idx.skipped_dirs = skipped;
    (idx, stats)
}

pub fn refresh_index(old: &Index, roots: &[String], excludes: &[String]) -> (Index, RefreshStats) {
    refresh_index_limited(old, roots, excludes, Limits::default())
}

pub fn open_path(path: &str) -> Result<(), String> {
    std::process::Command::new("xdg-open")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|e| e.to_string())
}

pub fn open_folder_of(path: &str) -> Result<(), String> {
    let p = Path::new(path);
    let dir = if p.is_dir() {
        p
    } else {
        p.parent().unwrap_or(p)
    };
    open_path(&dir.to_string_lossy())
}

// ---- v8: usage ranking (recent / frequent) ----
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UsageEntry {
    pub count: u64,
    pub last: i64,
}
impl UsageEntry {
    fn score(&self, now: i64) -> f64 {
        let age_days = ((now - self.last).max(0) as f64) / 86400.0;
        (self.count as f64) * (-age_days / 30.0).exp() + if age_days < 1.0 { 2.0 } else { 0.0 }
    }
}
pub fn load_usage() -> HashMap<String, UsageEntry> {
    std::fs::read_to_string(data_dir().join("usage.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}
pub fn record_open(path: &str) {
    let mut usage = load_usage();
    let e = usage
        .entry(path.to_string())
        .or_insert(UsageEntry { count: 0, last: 0 });
    e.count += 1;
    e.last = now_secs();
    // Keep the file bounded: drop the least useful entries past 5000.
    if usage.len() > 5000 {
        let now = now_secs();
        let mut v: Vec<(String, UsageEntry)> = usage.into_iter().collect();
        v.sort_by(|a, b| {
            b.1.score(now)
                .partial_cmp(&a.1.score(now))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v.truncate(4000);
        usage = v.into_iter().collect();
    }
    let _ = std::fs::create_dir_all(data_dir());
    if let Ok(text) = serde_json::to_string(&usage) {
        let _ = std::fs::write(data_dir().join("usage.json"), text);
    }
}
/// Most useful paths first (for the Recent/Frequent bar).
pub fn recent_paths(limit: usize) -> Vec<String> {
    let usage = load_usage();
    let now = now_secs();
    let mut v: Vec<(String, f64)> = usage
        .into_iter()
        .map(|(p, u)| {
            let s = u.score(now);
            (p, s)
        })
        .collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    v.into_iter().take(limit).map(|(p, _)| p).collect()
}

// ---- v8: document text extraction (PDF / office, when tools exist) ----
pub const DOC_EXTS: &[&str] = &["pdf", "docx", "odt", "xlsx", "pptx", "epub"];

fn run_capture(cmd: &str, args: &[&str], max_bytes: usize) -> Option<String> {
    // Read at most max_bytes from the child instead of collecting its
    // whole stdout and truncating after (a huge PDF's extracted text
    // was fully resident before the cap applied).
    let mut child = std::process::Command::new(cmd)
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let mut bytes = Vec::new();
    if let Some(mut so) = child.stdout.take() {
        let _ = so.by_ref().take(max_bytes as u64).read_to_end(&mut bytes);
    }
    // If we stopped at the cap the child may still be writing; kill it
    // rather than waiting for it to produce unbounded output.
    let _ = child.kill();
    let status = child.wait().ok()?;
    if !status.success() && bytes.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn strip_xml(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut in_tag = false;
    for c in xml.chars() {
        match c {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

/// Extract plain text from a document using installed tools only:
/// pdftotext (PDF), pandoc / odt2txt, or unzip+XML strip for OOXML/ODF/EPUB.
/// Returns None when no tool can read it — never guesses.
pub fn extract_document_text(path: &str, max_bytes: usize) -> Option<String> {
    let ext = ext_of_name(path).to_lowercase();
    match ext.as_str() {
        "pdf" => run_capture("pdftotext", &["-layout", path, "-"], max_bytes),
        "docx" | "xlsx" | "pptx" | "odt" | "epub" => {
            if let Some(t) = run_capture("pandoc", &["--to", "plain", path], max_bytes) {
                if !t.trim().is_empty() {
                    return Some(t);
                }
            }
            // unzip -p accepts wildcards. v8 read only pptx slide1 and
            // epub content.xml (which holds no body text), so later
            // slides and book chapters were never searched.
            let inners: &[&str] = match ext.as_str() {
                "docx" => &["word/document.xml"],
                "xlsx" => &["xl/sharedStrings.xml", "xl/worksheets/sheet*.xml"],
                "pptx" => &["ppt/slides/slide*.xml"],
                "epub" => &["*.xhtml", "*.html", "*.htm"],
                _ => &["content.xml"],
            };
            let mut text = String::new();
            for inner in inners {
                if text.len() >= max_bytes {
                    break;
                }
                if let Some(xml) = run_capture("unzip", &["-p", path, inner], max_bytes * 2) {
                    if !xml.trim().is_empty() {
                        text.push_str(&strip_xml(&xml));
                        text.push('\n');
                    }
                }
            }
            if text.trim().is_empty() {
                None
            } else {
                let mut end = max_bytes.min(text.len());
                while end > 0 && !text.is_char_boundary(end) {
                    end -= 1;
                }
                text.truncate(end);
                Some(text)
            }
        }
        _ => None,
    }
}

// ---- v8: preview ----
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Preview {
    pub kind: String, // text | image | pdf-image | none
    pub text: String,
    pub image_base64: String,
    pub truncated: bool,
}

fn base64_encode(data: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len() * 4 / 3 + 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        out.push(T[(b[0] >> 2) as usize] as char);
        out.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(b[2] & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn preview_file(path: &str) -> Preview {
    let ext = ext_of_name(path).to_lowercase();
    let none = Preview {
        kind: "none".into(),
        text: String::new(),
        image_base64: String::new(),
        truncated: false,
    };
    if TYPE_IMAGE.contains(&ext.as_str()) && ext != "svg" {
        if let Ok(meta) = std::fs::metadata(path) {
            if meta.len() <= 8 * 1024 * 1024 {
                if let Ok(bytes) = std::fs::read(path) {
                    return Preview {
                        kind: "image".into(),
                        text: String::new(),
                        image_base64: base64_encode(&bytes),
                        truncated: false,
                    };
                }
            }
        }
        return none;
    }
    if ext == "pdf" {
        // First page as PNG via pdftoppm when available.
        let tmp = std::env::temp_dir().join(format!("ors-preview-{}", std::process::id()));
        let prefix = tmp.to_string_lossy().into_owned();
        let ok = std::process::Command::new("pdftoppm")
            .args(["-png", "-f", "1", "-l", "1", "-r", "110", path, &prefix])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            for cand in [format!("{prefix}-1.png"), format!("{prefix}-01.png")] {
                if let Ok(bytes) = std::fs::read(&cand) {
                    let _ = std::fs::remove_file(&cand);
                    return Preview {
                        kind: "pdf-image".into(),
                        text: String::new(),
                        image_base64: base64_encode(&bytes),
                        truncated: false,
                    };
                }
            }
        }
        if let Some(t) = extract_document_text(path, 64 * 1024) {
            return Preview {
                kind: "text".into(),
                truncated: t.len() >= 64 * 1024,
                text: t.lines().take(200).collect::<Vec<_>>().join("\n"),
                image_base64: String::new(),
            };
        }
        return none;
    }
    if DOC_EXTS.contains(&ext.as_str()) {
        if let Some(t) = extract_document_text(path, 64 * 1024) {
            return Preview {
                kind: "text".into(),
                truncated: t.len() >= 64 * 1024,
                text: t.lines().take(200).collect::<Vec<_>>().join("\n"),
                image_base64: String::new(),
            };
        }
        return none;
    }
    // Plain text: first 64 KB, binary rejected.
    if let Ok(mut f) = std::fs::File::open(path) {
        let mut buf = vec![0u8; 64 * 1024];
        if let Ok(n) = f.read(&mut buf) {
            buf.truncate(n);
            if buf.iter().take(8192).any(|b| *b == 0) {
                return none;
            }
            let text = String::from_utf8_lossy(&buf).into_owned();
            return Preview {
                kind: "text".into(),
                truncated: n >= 64 * 1024,
                text: text.lines().take(200).collect::<Vec<_>>().join("\n"),
                image_base64: String::new(),
            };
        }
    }
    none
}

// ---- v8: batch file operations ----
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BatchResult {
    pub done: usize,
    pub failed: Vec<String>,
}

fn unique_dest(dir: &Path, name: &str) -> PathBuf {
    let mut cand = dir.join(name);
    let mut n = 1;
    while cand.exists() {
        let stem = Path::new(name)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| name.to_string());
        let ext = Path::new(name)
            .extension()
            .map(|s| format!(".{}", s.to_string_lossy()))
            .unwrap_or_default();
        cand = dir.join(format!("{stem} ({n}){ext}"));
        n += 1;
    }
    cand
}

pub fn batch_copy(paths: &[String], dest_dir: &str) -> BatchResult {
    let mut r = BatchResult::default();
    let dest = Path::new(dest_dir);
    if std::fs::create_dir_all(dest).is_err() {
        r.failed.push(format!("cannot create {dest_dir}"));
        return r;
    }
    for p in paths {
        let src = Path::new(p);
        let Some(name) = src.file_name().map(|s| s.to_string_lossy().into_owned()) else {
            r.failed.push(p.clone());
            continue;
        };
        let target = unique_dest(dest, &name);
        let ok = if src.is_dir() {
            copy_dir_recursive(src, &target)
        } else {
            std::fs::copy(src, &target)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        match ok {
            Ok(()) => r.done += 1,
            Err(e) => r.failed.push(format!("{p}: {e}")),
        }
    }
    r
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for ent in std::fs::read_dir(src).map_err(|e| e.to_string())?.flatten() {
        let target = dst.join(ent.file_name());
        if ent.path().is_dir() {
            copy_dir_recursive(&ent.path(), &target)?;
        } else {
            std::fs::copy(ent.path(), &target).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn batch_move(paths: &[String], dest_dir: &str) -> BatchResult {
    let copied = batch_copy(paths, dest_dir);
    let mut r = BatchResult {
        done: 0,
        failed: copied.failed,
    };
    if copied.done == paths.len() {
        for p in paths {
            let src = Path::new(p);
            let ok = if src.is_dir() {
                std::fs::remove_dir_all(src)
            } else {
                std::fs::remove_file(src)
            };
            match ok {
                Ok(()) => r.done += 1,
                Err(e) => r.failed.push(format!("{p}: copied but remove failed: {e}")),
            }
        }
    } else {
        r.done = copied.done;
        r.failed
            .push("move aborted for safety: not all copies succeeded, originals kept".into());
    }
    r
}

pub fn batch_trash(paths: &[String]) -> BatchResult {
    let mut r = BatchResult::default();
    for p in paths {
        let ok = std::process::Command::new("gio")
            .args(["trash", "--", p])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            r.done += 1;
            continue;
        }
        // Fallback: ~/.local/share/Trash/files with unique name.
        let trash = home_dir().join(".local/share/Trash/files");
        let _ = std::fs::create_dir_all(&trash);
        let src = Path::new(p);
        let Some(name) = src.file_name().map(|s| s.to_string_lossy().into_owned()) else {
            r.failed.push(p.clone());
            continue;
        };
        let target = unique_dest(&trash, &name);
        match std::fs::rename(src, &target) {
            Ok(()) => r.done += 1,
            Err(e) => r.failed.push(format!("{p}: {e}")),
        }
    }
    r
}

pub fn downloads_dir() -> PathBuf {
    std::env::var_os("XDG_DOWNLOAD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join("Downloads"))
}

/// Export result paths as txt/csv/json into ~/Downloads. Returns file path.
pub fn export_paths(paths: &[String], format: &str) -> Result<String, String> {
    let dir = downloads_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let stamp = now_secs();
    let (name, body) = match format {
        "csv" => (
            format!("omarealsearch-{stamp}.csv"),
            "path\n".to_string()
                + &paths
                    .iter()
                    .map(|p| format!("\"{}\"", p.replace('"', "\"\"")))
                    .collect::<Vec<_>>()
                    .join("\n"),
        ),
        "json" => (
            format!("omarealsearch-{stamp}.json"),
            serde_json::to_string_pretty(paths).map_err(|e| e.to_string())?,
        ),
        _ => (format!("omarealsearch-{stamp}.txt"), paths.join("\n")),
    };
    let file = dir.join(name);
    std::fs::write(&file, body).map_err(|e| e.to_string())?;
    Ok(file.to_string_lossy().into_owned())
}

// ---- v8: error log, settings backup/restore, update check, autostart ----
pub fn append_error_log(msg: &str) {
    let _ = std::fs::create_dir_all(data_dir());
    let file = data_dir().join("error.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file)
    {
        let _ = writeln!(f, "[{}] {}", now_secs(), msg);
    }
    // Rotate past ~1 MB so it never grows unbounded.
    if std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0) > 1024 * 1024 {
        let _ = std::fs::rename(&file, data_dir().join("error.log.1"));
    }
}

pub fn export_error_log() -> Result<String, String> {
    let src = data_dir().join("error.log");
    if !src.exists() {
        return Err("no error log yet".into());
    }
    let dir = downloads_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let dst = dir.join(format!("omarealsearch-error-{}.log", now_secs()));
    std::fs::copy(&src, &dst).map_err(|e| e.to_string())?;
    Ok(dst.to_string_lossy().into_owned())
}

pub fn export_settings() -> Result<String, String> {
    let dir = downloads_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let dst = dir.join(format!("omarealsearch-settings-{}.json", now_secs()));
    let text = serde_json::to_string_pretty(&load_settings()).map_err(|e| e.to_string())?;
    std::fs::write(&dst, text).map_err(|e| e.to_string())?;
    Ok(dst.to_string_lossy().into_owned())
}

pub fn import_settings(path: &str) -> Result<Settings, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let s: Settings = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    save_settings(&s)?;
    Ok(s)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateInfo {
    pub current: String,
    pub latest: String,
    pub update_available: bool,
}

fn version_tuple(v: &str) -> Vec<u64> {
    v.trim_start_matches('v')
        .split('.')
        .map(|p| {
            p.chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
        })
        .map(|p| p.parse().unwrap_or(0))
        .collect()
}

pub fn check_update(url: &str, current: &str) -> Result<UpdateInfo, String> {
    if url.trim().is_empty() {
        return Err("update URL is not set (Settings)".into());
    }
    let body = run_capture(
        "curl",
        &["-fsSL", "--max-time", "10", url.trim()],
        64 * 1024,
    )
    .ok_or("update check failed (network or URL)")?;
    let v: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("update response: {e}"))?;
    let latest = v
        .get("version")
        .or_else(|| v.get("tag_name"))
        .and_then(|x| x.as_str())
        .ok_or("update response has no version field")?
        .to_string();
    Ok(UpdateInfo {
        current: current.to_string(),
        update_available: version_tuple(&latest) > version_tuple(current),
        latest,
    })
}

pub fn set_autostart(enabled: bool) -> Result<(), String> {
    let dir = home_dir().join(".config/autostart");
    let file = dir.join("omarealsearch.desktop");
    if !enabled {
        let _ = std::fs::remove_file(&file);
        return Ok(());
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "omarealsearch".into());
    // APPIMAGE env holds the real path when running as an AppImage.
    let exe = std::env::var("APPIMAGE").unwrap_or(exe);
    let body = format!(
        "[Desktop Entry]\nType=Application\nName=OMA-RealSearch\nExec=\"{exe}\" --minimized --index-on-start\nX-GNOME-Autostart-enabled=true\n"
    );
    std::fs::write(&file, body).map_err(|e| e.to_string())
}

// ---- v8: inotify file-watch (incremental index, no periodic rebuild) ----
/// Watch roots recursively with inotify; call `on_change` (debounced) when
/// files are created/deleted/moved. Blocks until `stop` is set. Excluded
/// and system folders are not watched. Watch count is capped; past the cap
/// the watch is partial and the caller should say so.
pub fn watch_loop<F: FnMut()>(
    roots: &[String],
    excludes: &[String],
    stop: &std::sync::atomic::AtomicBool,
    mut on_change: F,
) {
    use std::os::unix::ffi::OsStrExt;
    let roots = normalize_roots(roots);
    let ctx = WalkCtx::new(&roots, excludes);
    let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    if fd < 0 {
        append_error_log("inotify_init1 failed; file watch disabled");
        return;
    }
    const MASK: u32 = libc::IN_CREATE
        | libc::IN_DELETE
        | libc::IN_MOVED_FROM
        | libc::IN_MOVED_TO
        | libc::IN_CLOSE_WRITE
        | libc::IN_DELETE_SELF
        | libc::IN_MOVE_SELF;
    let mut wd_dirs: HashMap<i32, PathBuf> = HashMap::new();
    let add_watch = |dir: &Path, wd_dirs: &mut HashMap<i32, PathBuf>| {
        if wd_dirs.len() >= 60_000 {
            return;
        }
        if let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) {
            let wd = unsafe { libc::inotify_add_watch(fd, c.as_ptr(), MASK) };
            if wd >= 0 {
                wd_dirs.insert(wd, dir.to_path_buf());
            }
        }
    };
    for root in &roots {
        let mut stack = vec![PathBuf::from(root)];
        while let Some(dir) = stack.pop() {
            if !dir.is_dir() {
                continue;
            }
            add_watch(&dir, &mut wd_dirs);
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for ent in rd.flatten() {
                    if ent.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        let name = ent.file_name().to_string_lossy().into_owned();
                        if ctx.descend(&ent.path(), &name) {
                            stack.push(ent.path());
                        }
                    }
                }
            }
        }
    }
    append_error_log(&format!("file watch started: {} folders", wd_dirs.len()));
    let mut buf = vec![0u8; 64 * 1024];
    let mut pending_since: Option<Instant> = None;
    while !stop.load(Ordering::Relaxed) {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n > 0 {
            // Parse events: watch newly created folders too.
            let mut off = 0usize;
            while off + 16 <= n as usize {
                let wd = i32::from_ne_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]));
                let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap_or([0; 4]));
                let name_len =
                    u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap_or([0; 4]))
                        as usize;
                if mask & libc::IN_ISDIR != 0
                    && mask & (libc::IN_CREATE | libc::IN_MOVED_TO) != 0
                    && name_len > 0
                    && off + 16 + name_len <= n as usize
                {
                    let raw = &buf[off + 16..off + 16 + name_len];
                    let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
                    if let Some(parent) = wd_dirs.get(&wd).cloned() {
                        let child = parent.join(String::from_utf8_lossy(&raw[..end]).into_owned());
                        let cname = child
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        if ctx.descend(&child, &cname) {
                            // Watch the whole moved-in/created tree, not
                            // just its top folder: v8 never saw changes
                            // inside nested subfolders of a moved tree.
                            let mut stack = vec![child];
                            while let Some(dir) = stack.pop() {
                                add_watch(&dir, &mut wd_dirs);
                                if let Ok(rd) = std::fs::read_dir(&dir) {
                                    for ent in rd.flatten() {
                                        if ent.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                                            let n = ent.file_name().to_string_lossy().into_owned();
                                            if ctx.descend(&ent.path(), &n) {
                                                stack.push(ent.path());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                off += 16 + name_len;
            }
            if pending_since.is_none() {
                pending_since = Some(Instant::now());
            }
        }
        if let Some(since) = pending_since {
            if since.elapsed() >= std::time::Duration::from_millis(800) {
                pending_since = None;
                on_change();
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(150));
    }
    unsafe { libc::close(fd) };
}
