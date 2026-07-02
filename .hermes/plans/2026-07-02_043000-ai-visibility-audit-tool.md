# AI Visibility Audit Tool — Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build a Python CLI that replicates the boringmarketer.com AI visibility audit pipeline — crawl a domain, check AI citation presence across ChatGPT/Perplexity/Claude/Gemini, generate a dark-themed HTML report.

**Architecture:** Modular Python CLI with four phases: domain crawl (BeautifulSoup + requests), AI visibility check (OpenAI/Anthropic/Perplexity/Gemini APIs), strategic analysis (LLM synthesis), HTML report generation (Jinja2 dark theme). All APIs optional — crawl + report work standalone.

**Tech Stack:** Python 3.11, requests, beautifulsoup4, Jinja2, python-dotenv, click (CLI), openai/anthropic/google-genai SDKs

**Project Location:** `C:\Users\julda\projects\aeo-audit-tool\` — standalone Python project. Phase 2 will integrate into `H:\Vibes\Authority website-Julian\01_Active_Projects\authority_hub\` as a Flask route.

---

## Architecture Overview

```
aeo-audit-tool/
├── audit.py                  # CLI entry point
├── requirements.txt
├── .env.example
├── src/
│   ├── __init__.py
│   ├── crawler.py            # Domain crawl + signal extraction
│   ├── visibility.py         # AI platform citation checks
│   ├── analyzer.py           # Strategic analysis + fix generation
│   ├── reporter.py           # HTML report generation
│   └── templates/
│       └── report.html       # Jinja2 dark-themed report template
├── output/                   # Generated reports land here
└── tests/
    ├── test_crawler.py
    ├── test_visibility.py
    ├── test_analyzer.py
    └── test_reporter.py
```

## Data Model

```python
# The report data structure (what gets passed to Jinja2)
{
    "domain": "paretotalent.com",
    "ai_coverage_pct": 0,
    "fixable_gaps": 5,
    "strategic_read": {
        "title": "Build a topical authority hub with answer-first content",
        "summary": "...",
        "the_play": "..."
    },
    "citation_matrix": {
        "topics": [
            {
                "name": "EA Matching Vendor Recommendations",
                "platforms": {
                    "chatgpt": {"covered": False, "cited_sources": ["bhsq.com", "..."]},
                    "perplexity": {"covered": False, "cited_sources": ["bhsq.com", "..."]},
                    "claude": {"covered": False, "cited_sources": ["bhsq.com", "..."]},
                    "gemini": {"covered": False, "cited_sources": ["bhsq.com", "..."]}
                }
            }
        ],
        "all_competitors": [
            {"domain": "bhsq.com", "citation_count": 3},
            ...
        ]
    },
    "crawl_signals": {
        "answer_capsules": 0,
        "stat_density": 1.8,
        "authorship_pages": 3,
        "schema_pages": 10,
        "health_score": 85,
        "pages_crawled": 10,
        "total_issues": 12,
        "issues_by_severity": {"critical": 1, "high": 2, "medium": 9},
        "issues": [
            {"category": "access_hygiene", "severity": "critical", "count": 1, "detail": "..."},
            {"category": "thin_content", "severity": "high", "count": 2, "detail": "..."},
        ]
    },
    "fixes": [
        {
            "title": "Add answer-first sections to key pages",
            "priority": "HIGH",
            "tag": "WORTH CITING",
            "first_step": "Turn sampled buyer questions into 3-5 answer-first pages...",
            "agent_fixable": True
        },
        ...
    ],
    "buyer_topics": ["EA Matching Vendor Recommendations", "Remote Chief of Staff Platforms", ...],
    "page_blueprints": {
        "listicles": {"format": "...", "word_count_range": "...", "first_move": "..."},
        "deep_guides": {"format": "...", "first_move": "..."}
    }
}
```

---

## Phase 1: Project Skeleton + Crawl Module

### Task 1.1: Create project structure

**Objective:** Set up directory tree, requirements, .env, and git repo

**Files:**
- Create: `C:\Users\julda\projects\aeo-audit-tool\requirements.txt`
- Create: `C:\Users\julda\projects\aeo-audit-tool\.env.example`
- Create: `C:\Users\julda\projects\aeo-audit-tool\.gitignore`
- Create: `C:\Users\julda\projects\aeo-audit-tool\src\__init__.py`

**Steps:**

```bash
mkdir -p /c/Users/julda/projects/aeo-audit-tool/{src/templates,output,tests}
cd /c/Users/julda/projects/aeo-audit-tool
git init
git checkout -b main
```

**requirements.txt:**
```
requests>=2.31
beautifulsoup4>=4.12
lxml>=5.0
click>=8.1
jinja2>=3.1
python-dotenv>=1.0
openai>=1.0
anthropic>=0.30
google-genai>=1.0
rich>=13.0
```

**.env.example:**
```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
PERPLEXITY_API_KEY=pplx-...
```

**.gitignore:**
```
.env
__pycache__/
output/*.html
*.pyc
```

**Verification:** `ls /c/Users/julda/projects/aeo-audit-tool/src/` shows `__init__.py` and `templates/`

---

### Task 1.2: Build the domain crawler

**Objective:** Crawl a domain, extract AI-readiness signals from up to 10 pages

**File:** Create `src/crawler.py`

**Core functions:**

```python
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import re
import time
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class CrawlResult:
    domain: str
    pages_crawled: int = 0
    pages_analyzed: list = field(default_factory=list)
    answer_capsules: int = 0          # H2/H3 with direct answer <p> following
    stat_density: float = 0.0         # data points per 100 words
    authorship_pages: int = 0         # pages with author byline
    schema_pages: int = 0             # pages with JSON-LD or microdata
    health_score: int = 0             # 0-100 composite
    total_word_count: int = 0
    thin_pages: list = field(default_factory=list)  # pages < 300 words
    missing_anchor_text: list = field(default_factory=list)
    question_headings: list = field(default_factory=list)
    has_ai_txt: bool = False
    has_llms_txt: bool = False
    robots_blocks_ai: bool = False
    issues: list = field(default_factory=list)

    @property
    def total_pages(self) -> int:
        return len(self.pages_analyzed)

def crawl_domain(domain: str, max_pages: int = 10) -> CrawlResult:
    """Crawl a domain and extract AI-readiness signals."""
    ...

def extract_answer_capsules(soup: BeautifulSoup) -> int:
    """Count H2/H3 elements followed by direct <p> answers within 200 chars."""
    ...

def extract_stat_density(text: str) -> float:
    """Count data points (numbers, percentages, currency) per 100 words."""
    ...

def check_authorship(soup: BeautifulSoup) -> bool:
    """Check for author bylines, author schema, or author meta tags."""
    ...

def check_schema(soup: BeautifulSoup) -> bool:
    """Check for JSON-LD or microdata schema markup."""
    ...

def check_health(url: str) -> dict:
    """Basic health checks: status code, word count, title, meta description."""
    ...

def check_robots_txt(domain: str) -> dict:
    """Check robots.txt for AI crawler directives."""
    ...
```

**Verification:** 
```bash
cd /c/Users/julda/projects/aeo-audit-tool
python -c "from src.crawler import crawl_domain; r = crawl_domain('example.com', max_pages=3); print(f'Pages: {r.total_pages}, Schema: {r.schema_pages}')"
```

---

### Task 1.3: Add buyer topic generation to crawler

**Objective:** After crawling, generate 4 buyer-intent query topics from page content

**Add to `src/crawler.py`:**

```python
def generate_buyer_topics(result: CrawlResult) -> list[str]:
    """
    From crawled page content, extract 4 buyer-intent topic areas.
    Uses keyword extraction + heuristics:
    - Look for pricing/buying intent words
    - Look for comparison/review patterns
    - Look for service/product category terms
    Returns list of 4 topic strings like:
    ["EA Matching Vendor Recommendations", "Remote Chief of Staff Platforms", ...]
    """
    ...
```

This runs locally if no LLM API is available. When LLM is available, use it for better topic generation.

**Verification:** Run on example.com and ensure 4 topic strings are generated.

---

## Phase 2: AI Visibility Module

### Task 2.1: Build API client factory

**Objective:** Create a unified interface for querying ChatGPT, Perplexity, Claude, Gemini

**File:** Create `src/visibility.py`

```python
from dataclasses import dataclass
from typing import Optional
import os

@dataclass
class VisibilityResult:
    platform: str           # "chatgpt" | "perplexity" | "claude" | "gemini"
    topic: str
    cited_sources: list[str]  # domains cited in AI response
    covered: bool            # target domain appears in cited_sources

class AIClient:
    """Factory that returns the right client per platform."""
    
    @staticmethod
    def query(platform: str, prompt: str) -> str:
        """Query an AI platform. Returns raw response text."""
        ...
    
    @staticmethod
    def extract_cited_domains(response: str) -> list[str]:
        """Extract domain names from AI response text."""
        ...
```

**Each platform query prompt template:**
```
I'm researching [TOPIC]. What are the top vendors, platforms, or services? 
List them with brief pros/cons. Include specific company names and domains.
```

**Verification:**
```bash
cd /c/Users/julda/projects/aeo-audit-tool
python -c "
from src.visibility import AIClient
# Test with one platform that has an API key
r = AIClient.query('chatgpt', 'What are the best EA matching services?')
print(r[:500])
"
```

---

### Task 2.2: Build citation matrix builder

**Objective:** Query all 4 platforms across all 4 topics, build the full citation matrix

**Add to `src/visibility.py`:**

```python
@dataclass
class CitationMatrix:
    domain: str
    topics: list[str]
    platforms: list[str] = field(default_factory=lambda: ["chatgpt", "perplexity", "claude", "gemini"])
    results: list[VisibilityResult] = field(default_factory=list)
    all_competitors: dict = field(default_factory=dict)  # domain -> count

def build_citation_matrix(domain: str, topics: list[str]) -> CitationMatrix:
    """
    For each topic × platform combination:
    1. Query the AI platform
    2. Extract cited domains from response
    3. Check if target domain is among them
    4. Build competitor frequency map
    Returns complete CitationMatrix.
    """
    ...

def run_without_apis(domain: str, topics: list[str]) -> CitationMatrix:
    """
    Fallback mode: use web search as proxy.
    Search each topic, extract domains from SERP results.
    Less accurate but no API keys needed.
    """
    ...
```

**Verification:**
```bash
python -c "
from src.crawler import crawl_domain, generate_buyer_topics
from src.visibility import build_citation_matrix

r = crawl_domain('paretotalent.com', max_pages=5)
topics = generate_buyer_topics(r)
print(f'Topics: {topics}')
# If API keys available:
# matrix = build_citation_matrix('paretotalent.com', topics)
# print(f'Coverage: {sum(1 for r in matrix.results if r.covered)}/{len(matrix.results)}')
"
```

---

## Phase 3: Strategic Analyzer

### Task 3.1: Build the analysis engine

**Objective:** Take crawl + visibility data and generate Strategic Read, fix list, and diagnosis

**File:** Create `src/analyzer.py`

```python
from dataclasses import dataclass
from src.crawler import CrawlResult
from src.visibility import CitationMatrix

@dataclass
class FixRecommendation:
    title: str
    priority: str       # "HIGH" | "MEDIUM" | "LOW"
    tag: str            # "WORTH CITING" | "FOUND" | "RECOMMENDED"
    first_step: str
    agent_fixable: bool = True

@dataclass
class StrategicAnalysis:
    title: str
    summary: str
    the_play: str

@dataclass
class AuditReport:
    domain: str
    ai_coverage_pct: float
    fixable_gaps: int
    strategic_read: StrategicAnalysis
    citation_matrix: CitationMatrix
    crawl_signals: CrawlResult
    fixes: list[FixRecommendation]

def analyze(crawl: CrawlResult, matrix: CitationMatrix) -> AuditReport:
    """
    Synthesize crawl + visibility data into a complete audit report.
    
    Uses heuristics for local execution, LLM for richer analysis when available.
    """
    ...
```

**Fix generation rules (heuristic baseline):**
1. If answer_capsules == 0 → HIGH: "Add answer-first sections to key pages"
2. If thin_pages > 0 → HIGH: "Pages with thin or non-extractable content (<300 words)"
3. If missing_anchor_text > 0 → MEDIUM: "Pages with internal links missing anchor text"
4. If question_headings > 0 and answer_capsules == 0 → MEDIUM: "Pages with question headings but no concise answer capsules"
5. If not has_ai_txt → LOW: "No ai.txt found"
6. If ai_coverage_pct == 0 → HIGH: Generate Strategic Read about building topical authority
7. Additional fixes based on crawl issues

**Verification:**
```bash
python -c "
from src.crawler import crawl_domain
from src.analyzer import analyze
r = crawl_domain('paretotalent.com', max_pages=5)
report = analyze(r, None)  # test without visibility matrix
print(f'Fixes: {len(report.fixes)}, Coverage: {report.ai_coverage_pct}%')
for f in report.fixes:
    print(f'  [{f.priority}] {f.title}')
"
```

---

## Phase 4: HTML Report Generator

### Task 4.1: Build the dark-themed Jinja2 template

**Objective:** Recreate the boringmarketer dark report design as a Jinja2 template

**File:** Create `src/templates/report.html`

The template must replicate:
- Dark navy background (#0a0e27 or similar)
- Cyan/blue primary text (#00d4ff or similar)
- Green accent for metrics
- Orange accent for warnings
- Gradient headers
- Section cards with borders
- Citation matrix table
- Fix cards with priority badges
- "AGENT-FIXABLE" tags
- Footer with disclaimer

**Key CSS variables:**
```css
:root {
    --bg-primary: #0a0e27;
    --bg-card: #111640;
    --text-primary: #e0e6ff;
    --text-accent: #00d4ff;
    --green: #00f5a0;
    --orange: #ff8c42;
    --red: #ff4757;
    --border: #1e2559;
}
```

**Template sections (in order):**
1. Header: logo/title + "Copy link" button
2. Audit Summary: domain, AI coverage %, fixable gaps
3. Strategic Read: title + summary + the play
4. Section 01: Citation Matrix (topics × platforms table)
5. Section 02: Crawl Signals (4 metric cards + health score + issues)
6. Section 03: Fixes (5 cards with priority badges)
7. Diagnosis CTA: "That's the diagnosis" + CTA buttons
8. Footer: disclaimer + copyright

**Verification:** Generate a test HTML with dummy data, open in browser.

---

### Task 4.2: Build the report generator module

**Objective:** Wire Jinja2 template with AuditReport data

**File:** Create `src/reporter.py`

```python
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pathlib import Path
from src.analyzer import AuditReport

def generate_report(report: AuditReport, output_dir: str = "output") -> str:
    """Generate HTML report from AuditReport data. Returns output file path."""
    template_dir = Path(__file__).parent / "templates"
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(['html'])
    )
    template = env.get_template("report.html")
    
    html = template.render(report=report)
    
    output_path = Path(output_dir) / f"{report.domain}-audit-{timestamp()}.html"
    output_path.write_text(html)
    
    return str(output_path)
```

---

## Phase 5: CLI + Integration

### Task 5.1: Build the CLI entry point

**Objective:** `python audit.py --domain example.com` runs the full pipeline

**File:** Create `audit.py`

```python
#!/usr/bin/env python3
"""AI Visibility Audit Tool — CLI entry point."""

import click
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.crawler import crawl_domain, generate_buyer_topics
from src.visibility import build_citation_matrix, run_without_apis
from src.analyzer import analyze
from src.reporter import generate_report

console = Console()

@click.command()
@click.option('--domain', '-d', required=True, help='Domain to audit (e.g., paretotalent.com)')
@click.option('--max-pages', default=10, help='Max pages to crawl')
@click.option('--no-ai', is_flag=True, help='Skip AI visibility checks (crawl only)')
@click.option('--output', '-o', default='output', help='Output directory for report')
def main(domain: str, max_pages: int, no_ai: bool, output: str):
    """Run a full AI visibility audit on a domain."""
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        # Phase 1: Queued
        task = progress.add_task("[cyan]Normalizing domain...", total=None)
        domain = domain.strip().lower().replace('https://', '').replace('http://', '').rstrip('/')
        
        # Phase 2: Crawling
        progress.update(task, description=f"[cyan]Crawling {domain}...")
        crawl = crawl_domain(domain, max_pages=max_pages)
        
        # Phase 3: Topic generation
        progress.update(task, description="[cyan]Generating buyer topics...")
        topics = generate_buyer_topics(crawl)
        
        # Phase 4: AI visibility
        if not no_ai:
            progress.update(task, description="[cyan]Checking AI visibility across ChatGPT, Perplexity, Claude, Gemini...")
            try:
                matrix = build_citation_matrix(domain, topics)
            except Exception as e:
                console.print(f"[yellow]AI check failed ({e}), using web search fallback...[/]")
                matrix = run_without_apis(domain, topics)
        else:
            matrix = run_without_apis(domain, topics)
        
        # Phase 5: Analyze
        progress.update(task, description="[cyan]Building report...")
        report = analyze(crawl, matrix)
        
        # Phase 6: Generate
        progress.update(task, description="[cyan]Generating HTML report...")
        output_path = generate_report(report, output_dir=output)
    
    console.print(f"\n[green]✓[/] Audit complete: {domain}")
    console.print(f"[green]✓[/] AI Coverage: {report.ai_coverage_pct}%")
    console.print(f"[green]✓[/] Fixable Gaps: {report.fixable_gaps}")
    console.print(f"[green]✓[/] Report: {output_path}")
    console.print(f"\n[dim]Open in browser to view the full report.[/]")

if __name__ == '__main__':
    main()
```

**Verification:**
```bash
cd /c/Users/julda/projects/aeo-audit-tool
python audit.py --domain example.com --no-ai --max-pages 3
# Should produce: output/example.com-audit-[timestamp].html
```

---

## Phase 6: Polish + Git

### Task 6.1: Add progress streaming + error handling

**Objective:** Better UX with progress stages, graceful degradation, retry logic

- Progress bar shows 4 phases with percentages
- API failures degrade gracefully (skip platform, continue with others)
- Timeout handling for slow sites
- Rate limit detection and backoff

### Task 6.2: Push to GitHub

**Objective:** Create repo and push

```bash
cd /c/Users/julda/projects/aeo-audit-tool
git add -A
git commit -m "feat: AI visibility audit tool v1 — crawl, visibility check, HTML report"
# Create repo on GitHub via MCP, then:
git remote add origin https://github.com/jlvisualdg/aeo-audit-tool.git
git push -u origin main
```

---

## Phase 7 (Future): Web Wrapper

### Task 7.1: Flask API endpoint

**File:** `src/web.py`

```python
from flask import Flask, request, jsonify, render_template
from src.crawler import crawl_domain
from src.analyzer import analyze

app = Flask(__name__)

@app.route('/api/audit', methods=['POST'])
def start_audit():
    data = request.json
    domain = data.get('domain')
    email = data.get('email')
    # Queue audit, return token
    ...

@app.route('/audit/<token>')
def view_report(token):
    # Serve generated HTML
    ...
```

### Task 7.2: Integrate into authority hub

Deploy as a route on Julian's Next.js authority hub site at `julianlopez.com/audit` — either as a subprocess, API proxy, or embedded iframe.

---

## Risk & Tradeoffs

| Risk | Mitigation |
|------|-----------|
| AI APIs expensive (16 queries per audit) | Cache results per domain+platform+topic; offer `--no-ai` flag |
| Perplexity doesn't have a public API | Use web search as proxy or skip Perplexity |
| Crawling gets blocked by WAF/CDN | Respect robots.txt, add delays, use real User-Agent |
| Report generation slow on large sites | Cap at 10 pages, cache crawl results |
| API keys required for full audit | `.env` file, graceful degradation without keys |
| HAR file had no API responses to reverse-engineer | Rebuilt from screenshot data model + JS constants |

## Verification Checklist

After all phases:
- [ ] `python audit.py --domain example.com --no-ai` produces valid HTML
- [ ] HTML report visually matches boringmarketer design
- [ ] Crawl signals are accurate (answer capsules, schema, stat density)
- [ ] Citation matrix renders correctly
- [ ] Fix recommendations are logical and prioritized
- [ ] Report opens in browser without errors
- [ ] Git repo pushed to GitHub
