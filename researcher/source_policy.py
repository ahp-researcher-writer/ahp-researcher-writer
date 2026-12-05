"""Where the researcher is allowed to search, decided per query.

  scholarly  -> searches are restricted to SCHOLARLY_DOMAINS (journals, databases, universities, reference works)
  general    -> the open web, minus the exclude list in utils.py (social media, Q&A, junk sites)
  open       -> any website, nothing excluded: shopping, local businesses, social media, forums, reviews

The mode is chosen automatically by an LLM (see SOURCE_MODE_PROMPT in prompt.py); heuristic_mode() is the
no-LLM fallback. Force a mode with the SOURCE_MODE env var: auto (default) | scholarly | general.
Tavily is given explicit domains; wildcard patterns such as *.edu are not used because they are unverified.
"""
import re

SCHOLARLY_DOMAINS = [
    # preprints, indexes, publishers
    "arxiv.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "semanticscholar.org", "researchgate.net",
    "nature.com", "science.org", "sciencedirect.com", "springer.com", "link.springer.com",
    "wiley.com", "onlinelibrary.wiley.com", "tandfonline.com", "sagepub.com", "journals.sagepub.com",
    "plos.org", "journals.plos.org", "cell.com", "pnas.org", "frontiersin.org", "mdpi.com",
    "elifesciences.org", "acs.org", "rsc.org", "aps.org", "iop.org", "degruyter.com", "brill.com",
    "cambridge.org", "academic.oup.com", "oup.com", "muse.jhu.edu", "jstor.org",
    # computing / engineering
    "ieee.org", "ieeexplore.ieee.org", "acm.org", "dl.acm.org",
    # medicine and public health
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "europepmc.org", "nih.gov", "thelancet.com",
    "nejm.org", "bmj.com", "jamanetwork.com", "who.int", "cdc.gov",
    # science agencies
    "nasa.gov", "noaa.gov",
    # reference works and survey research (humanities / social science questions)
    "britannica.com", "plato.stanford.edu", "iep.utm.edu", "oxfordreference.com",
    "oxfordbibliographies.com", "pewresearch.org",
]

_HINTS = re.compile(
    r"scholar|scientific|peer[- ]review|academic|journal|systematic review|meta-analys|literature review|"
    r"clinical|randomi[sz]ed|research paper|arxiv|pubmed|empirical|epidemiolog|pathophysiolog",
    re.I,
)


_OPEN_HINTS = re.compile(
    r"\bbuy\b|\bshop|\bstore\b|\bprice|\bdeal\b|\bcheap|near me|\blocal\b|restaurant|\bcafe\b|"
    r"instagram|facebook|tiktok|reddit|youtube|influencer|marketplace|\breviews?\b",
    re.I,
)


def heuristic_mode(text: str) -> str:
    """Keyword fallback used when the LLM classifier fails."""
    if _HINTS.search(text or ""):
        return "scholarly"
    return "open" if _OPEN_HINTS.search(text or "") else "general"
