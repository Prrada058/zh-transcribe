"""Dual-layer vocabulary loading, acoustic hotword filtering, and single-pass safe replacement."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import resources
import os
from pathlib import Path
import re

MAX_ACOUSTIC_HOTWORDS = 200

_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]{1,10}$")
_PURE_ASCII_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{1,14}$")
_MIXED_SHORT_PROPER_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9]{2,10}$")
_ASCII_ALNUM_RE = re.compile(r"^[A-Za-z0-9]$")
_HAS_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")

VALID_DOMAINS: dict[str, str] = {
    "tech": "tech_ai.txt",
    "tech_ai": "tech_ai.txt",
    "business": "business.txt",
}


class VocabConfigError(Exception):
    """Raised when vocabulary arguments or files are invalid (Exit Code 1)."""


def get_user_common_vocab_path() -> Path:
    """Return the fixed user personal vocabulary path (~/.config/zh-transcribe/common.txt)."""
    cfg_dir = os.environ.get("ZH_TRANSCRIBE_CONFIG_DIR", "~/.config/zh-transcribe")
    return Path(cfg_dir).expanduser() / "common.txt"


def _read_packaged_vocab(filename: str) -> str:
    pkg_files = resources.files("zh_transcribe.vocab_data")
    return (pkg_files / filename).read_text(encoding="utf-8")


def ensure_user_common_vocab() -> tuple[Path | None, str]:
    """Ensure ~/.config/zh-transcribe/common.txt exists, falling back to packaged template if sandboxed/unwritable."""
    user_path = get_user_common_vocab_path()
    try:
        if user_path.is_file():
            return user_path, user_path.read_text(encoding="utf-8")
    except OSError:
        return None, _read_packaged_vocab("common.txt")

    template_text = _read_packaged_vocab("common.txt")
    try:
        user_path.parent.mkdir(parents=True, exist_ok=True)
        user_path.write_text(template_text, encoding="utf-8")
        return user_path, template_text
    except OSError:
        return None, template_text


def parse_domains(domain_arg: str | None) -> list[str]:
    """Normalize --domain comma-separated specification into canonical ['tech', 'business'] list."""
    if not domain_arg or not domain_arg.strip():
        return []

    canonical: list[str] = []
    for raw_token in re.split(r"[,，\s]+", domain_arg.strip()):
        if not raw_token:
            continue
        token = raw_token.lower()
        if token == "all":
            for d in ("tech", "business"):
                if d not in canonical:
                    canonical.append(d)
        elif token in VALID_DOMAINS:
            norm = "tech" if token in ("tech", "tech_ai") else "business"
            if norm not in canonical:
                canonical.append(norm)
        else:
            raise VocabConfigError(
                f"Unknown --domain '{raw_token}'. Valid choices: tech, business, tech,business, all."
            )
    return canonical


@dataclass(frozen=True)
class _ParsedRule:
    wrong: str
    right: str
    priority: int


class VocabularyBundle:
    """Compiled acoustic hotwords and single-pass post-processing replacement engine."""

    def __init__(
        self,
        acoustic_hotwords: list[str],
        rules: list[_ParsedRule],
        fingerprint_material: str,
    ) -> None:
        self.acoustic_hotwords = acoustic_hotwords
        self.hotword_string = " ".join(acoustic_hotwords)
        self.signature = hashlib.sha256(fingerprint_material.encode("utf-8")).hexdigest()[:16]
        self._regex, self._group_targets = self._compile_single_pass_regex(rules)

    @staticmethod
    def _build_pattern_for_wrong(wrong: str) -> list[tuple[int, str]]:
        """Build regex pattern(s) with ASCII alphanumeric boundary protection for a wrong variant."""
        tokens = wrong.split()
        if not tokens:
            return []

        results: list[tuple[int, str]] = []

        # Single-letter/digit spaced acronyms like 'o k r' or 'k 8 s'
        if len(tokens) >= 2 and all(len(t) == 1 and _ASCII_ALNUM_RE.match(t) for t in tokens):
            spaced_body = r"[\s.]*".join(re.escape(t) for t in tokens)
            guarded = rf"(?<![A-Za-z0-9])(?:{spaced_body})(?![A-Za-z0-9])"
            # Effective length covers both spaced and compact forms reasonably
            results.append((len(tokens), guarded))
            return results

        if len(tokens) >= 2:
            if all(all(ch.isascii() and ch.isalnum() for ch in t) for t in tokens):
                body = r"\s*".join(re.escape(t) for t in tokens)
            else:
                body = r"\s+".join(re.escape(t) for t in tokens)
        else:
            body = re.escape(tokens[0])

        prefix = r"(?<![A-Za-z0-9])" if _ASCII_ALNUM_RE.match(wrong[0]) else ""
        suffix = r"(?![A-Za-z0-9])" if _ASCII_ALNUM_RE.match(wrong[-1]) else ""
        results.append((len(wrong), f"{prefix}{body}{suffix}"))
        return results

    @classmethod
    def _compile_single_pass_regex(
        cls, rules: list[_ParsedRule]
    ) -> tuple[re.Pattern[str] | None, dict[str, str]]:
        if not rules:
            return None, {}

        # Deduplicate wrong patterns keeping highest priority (lowest priority int)
        entries: list[tuple[int, int, str, str]] = []  # (-eff_len, priority, pattern, target)
        seen_patterns: set[str] = set()

        # 1. Identity self-protection for non-ASCII targets (prevents '千问 -> 通义千问' doubling '通义千问')
        protected_targets: set[str] = set()
        for rule in rules:
            if not _HAS_ASCII_LETTER_RE.search(rule.right) and len(rule.right) >= 2:
                protected_targets.add(rule.right)
            elif rule.wrong.lower() in rule.right.lower() and rule.wrong.lower() != rule.right.lower():
                protected_targets.add(rule.right)

        for target in protected_targets:
            for eff_len, pat in cls._build_pattern_for_wrong(target):
                key = pat.lower()
                if key not in seen_patterns:
                    seen_patterns.add(key)
                    entries.append((-eff_len, -1, pat, target))

        # 2. Actual replacement rules
        for rule in rules:
            for eff_len, pat in cls._build_pattern_for_wrong(rule.wrong):
                key = pat.lower()
                if key not in seen_patterns:
                    seen_patterns.add(key)
                    entries.append((-eff_len, rule.priority, pat, rule.right))

        if not entries:
            return None, {}

        # Sort strictly by longest match first, then highest priority
        entries.sort(key=lambda item: (item[0], item[1]))

        named_parts: list[str] = []
        group_targets: dict[str, str] = {}
        for idx, (_, _, pat, target) in enumerate(entries):
            group_name = f"r{idx}"
            named_parts.append(f"(?P<{group_name}>{pat})")
            group_targets[group_name] = target

        combined = "|".join(named_parts)
        return re.compile(combined, re.IGNORECASE), group_targets

    def replace_text(self, text: str) -> str:
        """Execute single-pass replacement without nested or chained corruption."""
        if not text or self._regex is None:
            return text

        targets = self._group_targets

        def _repl(match: re.Match[str]) -> str:
            group_name = match.lastgroup
            if group_name and group_name in targets:
                return targets[group_name]
            return match.group(0)

        return self._regex.sub(_repl, text)


def _qualifies_acoustic_hotword(word: str, from_mapping_target: bool, is_preset_domain: bool) -> str | None:
    """Validate and normalize a candidate term for SeACo-Paraformer vocab8404 bias decoder."""
    candidate = word.strip()
    if not candidate or any(ch.isspace() for ch in candidate):
        return None

    if _PURE_CJK_RE.match(candidate):
        if from_mapping_target and len(candidate) < 2:
            return None
        return candidate

    if _PURE_ASCII_WORD_RE.match(candidate):
        # Skip short 2-3 letter English abbreviations in preset mapping targets to avoid Chinese syllable false bias
        if is_preset_domain and from_mapping_target and len(candidate) < 5:
            return None
        return candidate.lower()

    if not from_mapping_target and _MIXED_SHORT_PROPER_RE.match(candidate):
        return candidate.lower()

    return None


def _parse_vocab_text(
    content: str,
    priority: int,
    is_preset_domain: bool,
    acoustic_out: list[str],
    acoustic_seen: set[str],
    rules_out: list[_ParsedRule],
) -> None:
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip inline comment only when preceded by whitespace
        comment_match = re.search(r"\s+#", line)
        if comment_match:
            line = line[: comment_match.start()].strip()
        if not line:
            continue

        if "->" in line:
            left, right = [part.strip() for part in line.split("->", 1)]
            if not left or not right:
                continue
            rules_out.append(_ParsedRule(wrong=left, right=right, priority=priority))
            hw = _qualifies_acoustic_hotword(right, from_mapping_target=True, is_preset_domain=is_preset_domain)
            if hw and hw not in acoustic_seen:
                acoustic_seen.add(hw)
                acoustic_out.append(hw)
        else:
            hw = _qualifies_acoustic_hotword(line, from_mapping_target=False, is_preset_domain=is_preset_domain)
            if hw and hw not in acoustic_seen:
                acoustic_seen.add(hw)
                acoustic_out.append(hw)


def load_vocabulary(
    hotwords_arg: str | None = None,
    vocab_files: list[str] | None = None,
    domains: list[str] | None = None,
    no_default_vocab: bool = False,
) -> VocabularyBundle:
    """Load, prioritize, validate, and compile all active vocabulary sources."""
    acoustic: list[str] = []
    acoustic_seen: set[str] = set()
    rules: list[_ParsedRule] = []
    fp_parts: list[str] = []

    # Priority 0: --hotwords CLI inline items (comma or Chinese comma separated)
    if hotwords_arg and hotwords_arg.strip():
        inline_lines = "\n".join(
            token.strip() for token in re.split(r"[,，\n]+", hotwords_arg) if token.strip()
        )
        fp_parts.append(f"hotwords:{inline_lines}")
        _parse_vocab_text(
            inline_lines,
            priority=0,
            is_preset_domain=False,
            acoustic_out=acoustic,
            acoustic_seen=acoustic_seen,
            rules_out=rules,
        )

    # Priority 1: --vocab custom files
    for idx, vf in enumerate(vocab_files or []):
        vpath = Path(vf).expanduser()
        if not vpath.is_file():
            raise VocabConfigError(f"Vocabulary file does not exist: {vf}")
        try:
            vtext = vpath.read_text(encoding="utf-8")
        except OSError as exc:
            raise VocabConfigError(f"Cannot read vocabulary file '{vf}': {exc}") from exc
        fp_parts.append(f"vocab_file:{vpath.resolve()}:{vtext}")
        _parse_vocab_text(
            vtext,
            priority=10 + idx,
            is_preset_domain=False,
            acoustic_out=acoustic,
            acoustic_seen=acoustic_seen,
            rules_out=rules,
        )

    # Priority 2: ~/.config/zh-transcribe/common.txt (unless --no-default-vocab)
    if not no_default_vocab:
        _, common_text = ensure_user_common_vocab()
        fp_parts.append(f"common:{common_text}")
        _parse_vocab_text(
            common_text,
            priority=100,
            is_preset_domain=False,
            acoustic_out=acoustic,
            acoustic_seen=acoustic_seen,
            rules_out=rules,
        )

    # Priority 3: --domain preset files
    for d_idx, domain in enumerate(domains or []):
        filename = VALID_DOMAINS[domain]
        dtext = _read_packaged_vocab(filename)
        fp_parts.append(f"domain:{domain}:{dtext}")
        _parse_vocab_text(
            dtext,
            priority=200 + d_idx,
            is_preset_domain=True,
            acoustic_out=acoustic,
            acoustic_seen=acoustic_seen,
            rules_out=rules,
        )

    capped_acoustic = acoustic[:MAX_ACOUSTIC_HOTWORDS]
    return VocabularyBundle(
        acoustic_hotwords=capped_acoustic,
        rules=rules,
        fingerprint_material="\n---\n".join(fp_parts),
    )
