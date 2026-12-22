//! Co-drafter flags and the startup index over the text files of a workspace.
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bare_model::codrafter::WorkspaceSuffixIndex;

use super::ModelKind;

const MAX_FILE_BYTES: u64 = 1 << 20;
const MAX_TOKENS: usize = 4_000_000;
const SKIPPED: &[&str] = &[".git", "target", "node_modules"];
const ENV: &str = "BARE_WORKSPACE_INDEX";

/// `--workspace-index`, `--no-codrafter` and `--codrafter-calib`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CodrafterFlags {
    /// Files or directories to index.
    pub(crate) workspace: Vec<PathBuf>,
    pub(crate) disabled: bool,
    /// Learn from the drafts that a session rejects.
    pub(crate) calib: bool,
}

impl CodrafterFlags {
    pub(crate) fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--workspace-index" => {
                let value = args.get(*i + 1).filter(|v| !v.starts_with('-'));
                let paths = parse_paths(value.map_or("", String::as_str));
                if paths.is_empty() {
                    return Err("--workspace-index requires a path, or several separated by commas".into());
                }
                self.workspace.extend(paths);
                *i += 1;
            }
            "--no-codrafter" => self.disabled = true,
            "--codrafter-calib" => self.calib = true,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Reject contradictory flags and missing paths.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.disabled && (self.calib || !self.workspace.is_empty()) {
            let flag = if self.calib { "--codrafter-calib" } else { "--workspace-index" };
            return Err(format!("--no-codrafter cannot be combined with {flag}"));
        }
        self.workspace.iter().try_for_each(|path| check_root(path, "--workspace-index"))
    }

    /// Reject the flags for models without a co-drafter.
    pub(crate) fn check_model(&self, kind: ModelKind) -> Result<(), String> {
        let flag = if !self.workspace.is_empty() {
            "--workspace-index"
        } else if self.disabled {
            "--no-codrafter"
        } else if self.calib {
            "--codrafter-calib"
        } else {
            return Ok(());
        };
        if kind == ModelKind::MuseGlimmer {
            return Ok(());
        }
        Err(format!("{flag} requires Muse Glimmer"))
    }

    /// Paths to index. The flag replaces `BARE_WORKSPACE_INDEX`, and `--no-codrafter`
    /// ignores it.
    pub(crate) fn roots(&self) -> Result<Vec<PathBuf>, String> {
        self.roots_with(std::env::var(ENV).ok().as_deref())
    }

    fn roots_with(&self, env: Option<&str>) -> Result<Vec<PathBuf>, String> {
        if self.disabled || !self.workspace.is_empty() {
            return Ok(self.workspace.clone());
        }
        let roots = parse_paths(env.unwrap_or_default());
        roots.iter().try_for_each(|path| check_root(path, ENV))?;
        Ok(roots)
    }
}

fn parse_paths(list: &str) -> Vec<PathBuf> {
    list.split(',').map(str::trim).filter(|p| !p.is_empty()).map(PathBuf::from).collect()
}

fn check_root(path: &Path, source: &str) -> Result<(), String> {
    std::fs::metadata(path).map(|_| ()).map_err(|e| format!("{source} {}: {e}", path.display()))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WorkspaceIndexStats {
    pub(crate) files: usize,
    pub(crate) tokens: usize,
    pub(crate) entries: usize,
    /// Reading, tokenizing and indexing.
    pub(crate) build_ms: f64,
}

/// Index the UTF-8 files under `roots`, in path order. Each file is one document. Skips build
/// and VCS directories, symlinks, binaries and files over 1 MiB, and stops at 4M tokens.
pub(crate) fn build(
    roots: &[PathBuf],
    tokenize: impl FnMut(&str) -> Result<Vec<u32>, String>,
) -> Result<(Arc<WorkspaceSuffixIndex>, WorkspaceIndexStats), String> {
    build_capped(roots, MAX_TOKENS, tokenize)
}

fn build_capped(
    roots: &[PathBuf],
    max_tokens: usize,
    mut tokenize: impl FnMut(&str) -> Result<Vec<u32>, String>,
) -> Result<(Arc<WorkspaceSuffixIndex>, WorkspaceIndexStats), String> {
    let start = Instant::now();
    let mut documents = Vec::new();
    let mut tokens = 0;
    // Roots may overlap.
    let mut seen = HashSet::new();
    // Last in, first out: push entries in reverse to visit them in order.
    let mut pending = Vec::new();
    for root in roots.iter().rev() {
        pending.push(root.canonicalize().map_err(|e| format!("{}: {e}", root.display()))?);
    }
    while let Some(path) = pending.pop() {
        if tokens == max_tokens {
            break;
        }
        // Files may vanish or be unreadable while the index is built.
        let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
        if !(meta.is_dir() || meta.is_file()) || !seen.insert(path.clone()) {
            continue;
        }
        if meta.is_dir() {
            let Ok(entries) = std::fs::read_dir(&path) else { continue };
            let mut children: Vec<_> = entries
                .flatten()
                .filter(|e| !SKIPPED.iter().any(|name| e.file_name() == *name))
                .map(|e| e.path())
                .collect();
            children.sort_unstable_by(|a, b| b.cmp(a));
            pending.extend(children);
            continue;
        }
        let Some(text) = read_text(&path) else { continue };
        let mut ids = tokenize(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        ids.truncate(max_tokens - tokens);
        if !ids.is_empty() {
            tokens += ids.len();
            documents.push(ids);
        }
    }
    let index = WorkspaceSuffixIndex::build(&documents);
    let stats = WorkspaceIndexStats {
        files: documents.len(),
        tokens,
        entries: index.entries(),
        build_ms: start.elapsed().as_secs_f64() * 1e3,
    };
    Ok((Arc::new(index), stats))
}

/// `None` for binary, large and unreadable files.
fn read_text(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_FILE_BYTES || bytes.contains(&0) {
        return None;
    }
    String::from_utf8(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_model::codrafter::SuffixQueryScratch;

    struct TestDir(PathBuf);
    impl TestDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("bare-workspace-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir(&dir).unwrap();
            Self(dir.canonicalize().unwrap())
        }
        fn write(&self, path: &str, bytes: impl AsRef<[u8]>) {
            let path = self.0.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn bytes(text: &str) -> Result<Vec<u32>, String> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn next(index: &WorkspaceSuffixIndex, context: &str) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        index.query_into(&bytes(context).unwrap(), 4, 4, &mut SuffixQueryScratch::new(), &mut out);
        out.iter().map(|c| c.tokens().to_vec()).collect()
    }
    fn parse(args: &[&str]) -> Result<CodrafterFlags, String> {
        let args: Vec<_> = args.iter().map(|s| s.to_string()).collect();
        let mut flags = CodrafterFlags::default();
        let mut i = 0;
        while i < args.len() {
            assert!(flags.parse_flag(&args, &mut i)?, "{}", args[i]);
            i += 1;
        }
        Ok(flags)
    }

    #[test]
    fn indexes_text_files_with_document_boundaries() {
        let dir = TestDir::new("walk");
        dir.write("a.rs", "fn alpha() {}");
        dir.write("src/b.txt", "xyzzy");
        dir.write("empty", "");
        dir.write("full.txt", vec![b' '; MAX_FILE_BYTES as usize]);
        dir.write("large.txt", vec![b' '; MAX_FILE_BYTES as usize + 1]);
        dir.write("nul.bin", b"text\0text");
        dir.write("latin1.txt", b"caf\xe9");
        for skipped in SKIPPED {
            dir.write(&format!("src/{skipped}/c.rs"), "skipped");
        }
        dir.write("src/target.rs", "kept");
        std::os::unix::fs::symlink(&dir.0, dir.0.join("loop")).unwrap();

        let mut texts = Vec::new();
        // A nested root repeats files of the first.
        let roots = [dir.0.clone(), dir.0.join("src")];
        let (index, stats) = build(&roots, |text| {
            texts.push(text.trim().to_owned());
            bytes(&text[..text.len().min(100)])
        })
        .unwrap();
        assert_eq!(texts, ["fn alpha() {}", "", "", "xyzzy", "kept"]);
        assert_eq!((stats.files, stats.tokens), (4, 13 + 100 + 5 + 4));
        assert_eq!((stats.entries, stats.tokens), (index.entries(), index.len()));
        assert_eq!(next(&index, "fn al"), [bytes("pha(").unwrap()]);
        // The last tokens of a file have no continuation.
        assert!(next(&index, "zzy").is_empty());
    }

    #[test]
    fn stops_at_the_token_cap_and_reports_errors() {
        let dir = TestDir::new("cap");
        for name in ["a", "b", "c"] {
            dir.write(name, "12345678");
        }
        let roots = [dir.0.clone()];
        let mut files = 0;
        let (index, stats) = build_capped(&roots, 12, |text| {
            files += 1;
            bytes(text)
        })
        .unwrap();
        assert_eq!((files, stats.files, stats.tokens, index.len()), (2, 2, 12, 12));
        let err = build(&roots, |_| Err("bad token".into())).unwrap_err();
        assert!(err.contains("bad token") && err.ends_with("a: bad token"), "{err}");
        assert!(build(&[dir.0.join("missing")], bytes).unwrap_err().contains("missing"));
        // A root may be a file or a directory with a skipped name.
        dir.write("target/d", "abc");
        let (_, stats) = build(&[dir.0.join("a"), dir.0.join("target")], bytes).unwrap();
        assert_eq!((stats.files, stats.tokens), (2, 11));
        let (index, stats) = build(&[], bytes).unwrap();
        assert!(index.is_empty() && stats.files == 0);
    }

    #[test]
    fn parses_and_validates_flags() {
        let flags = parse(&["--workspace-index", "/, /tmp", "--codrafter-calib", "--workspace-index", "/usr"]).unwrap();
        assert_eq!(flags.workspace, ["/", "/tmp", "/usr"].map(PathBuf::from));
        assert!(flags.calib && !flags.disabled);
        flags.validate().unwrap();
        flags.check_model(ModelKind::MuseGlimmer).unwrap();
        for flag in [&["--workspace-index", "/"][..], &["--no-codrafter"], &["--codrafter-calib"]] {
            let err = parse(flag).unwrap().check_model(ModelKind::Qwen35).unwrap_err();
            assert_eq!(err, format!("{} requires Muse Glimmer", flag[0]));
        }
        for invalid in [&["--workspace-index"][..], &["--workspace-index", ","], &["--workspace-index", "--spec"]] {
            assert!(parse(invalid).unwrap_err().contains("--workspace-index"));
        }
        for flag in [&["--codrafter-calib"][..], &["--workspace-index", "/"]] {
            let err = parse(&[&["--no-codrafter"], flag].concat()).unwrap().validate().unwrap_err();
            assert!(err.contains("--no-codrafter") && err.contains(flag[0]), "{err}");
        }
        let err = parse(&["--workspace-index", "/nonexistent/bare"]).unwrap().validate().unwrap_err();
        assert!(err.contains("/nonexistent/bare"), "{err}");
        CodrafterFlags::default().check_model(ModelKind::Qwen35).unwrap();
    }

    #[test]
    fn flags_override_the_environment() {
        let none = CodrafterFlags::default();
        assert!(none.roots_with(None).unwrap().is_empty());
        assert!(none.roots_with(Some("")).unwrap().is_empty());
        assert_eq!(none.roots_with(Some("/,/usr")).unwrap(), ["/", "/usr"].map(PathBuf::from));
        assert!(none.roots_with(Some("/nonexistent/bare")).unwrap_err().contains(ENV));
        let flag = parse(&["--workspace-index", "/tmp"]).unwrap();
        assert_eq!(flag.roots_with(Some("/nonexistent/bare")).unwrap(), [PathBuf::from("/tmp")]);
        let off = parse(&["--no-codrafter"]).unwrap();
        assert!(off.roots_with(Some("/nonexistent/bare")).unwrap().is_empty());
        off.validate().unwrap();
    }

    #[test]
    fn every_route_checks_the_flags_before_loading() {
        let dir = TestDir::new("routes");
        let model = dir.0.to_str().unwrap();
        for route in [crate::run_inference, crate::run_bench, crate::run_serve] {
            let error = |kind: &str, flags: &[&str]| {
                dir.write("config.json", format!(r#"{{"model_type":"{kind}"}}"#));
                let args: Vec<_> = [&[model], flags].concat().iter().map(|s| s.to_string()).collect();
                route(&args).unwrap_err()
            };
            for flags in [&["--workspace-index", "/"][..], &["--no-codrafter"], &["--codrafter-calib"]] {
                assert_eq!(error("qwen3_5", flags), format!("{} requires Muse Glimmer", flags[0]));
            }
            let err = error("muse_glimmer", &["--no-codrafter", "--codrafter-calib"]);
            assert_eq!(err, "--no-codrafter cannot be combined with --codrafter-calib");
            let err = error("muse_glimmer", &["--workspace-index", "/nonexistent/bare"]);
            assert!(err.starts_with("--workspace-index /nonexistent/bare: "), "{err}");
        }
        let args = ["--workspace-index", "/"].map(String::from);
        assert!(crate::run_bench(&args).unwrap_err().contains("Live-server"));
        let mut engine = crate::EngineOptions::default();
        assert!(engine.parse_flag(&args, &mut 0).unwrap());
        assert_eq!(engine.muse.codrafter.workspace, [PathBuf::from("/")]);
    }

    #[test]
    #[ignore = "requires MUSE_GLIMMER_DIR and BARE_WORKSPACE_INDEX"]
    fn indexes_a_real_workspace() {
        let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
        let tok = bare_model::BareTokenizer::from_dir(Path::new(&dir)).unwrap();
        let roots = CodrafterFlags::default().roots().unwrap();
        let rss = || {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let line = status.lines().find(|l| l.starts_with("VmRSS")).unwrap().to_owned();
            line
        };
        let before = rss();
        let (index, stats) = build(&roots, |text| tok.encode(text, false)).unwrap();
        println!("{stats:?}\nbefore {before}\nafter  {}", rss());
        assert_eq!(index.len(), stats.tokens);
    }
}
