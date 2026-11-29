"""Curated allowlist for the AutoMathText/OpenWebMath web slice (math/amt_web), v4 after audit rounds 1-3 (lmfdb data pages, mathinsight course admin pages removed) (nrich/wikiversity user pages/Maple-GUI pages removed) (v1 = broad domain list + university suffixes graded only ~60% A/B).
Allowed = (registered domain in ALLOW_DOMAINS) or (URL host in ALLOW_HOSTS) with URL-path rules. Everything else is dropped (when in doubt, drop).
Excluded on purpose: StackExchange/MathOverflow (en_ref), forums, comment-heavy blogs (see web_filters), homework farms, test-prep, course syllabi, Khan/CK-12 (screen-reader text/boilerplate)."""
from urllib.parse import urlparse
ALLOW_DOMAINS = set("""
proofwiki.org encyclopediaofmath.org ncatlab.org planetmath.org wikipedia.org wikibooks.org sagemath.org sympy.org scipy.org numpy.org scikit-learn.org
statsmodels.org julialang.org mc-stan.org pymc.io networkx.org oeis.org cut-the-knot.org kerodon.net projecteuclid.org themathdoctors.org betterexplained.com
jeremykun.com johndcook.com math3ma.com hamkins.org isa-afp.org bookofproofs.org specialfunctionswiki.org abstractmath.org analyzemath.com
undergroundmathematics.org illustrativemathematics.org subwiki.org azimuthproject.org gap-system.org mathlesstraveled.com cp-algorithms.com
""".split())
ALLOW_HOSTS_SUFFIX = ("stacks.math.columbia.edu", "ocw.mit.edu", "math.mit.edu", "mathworld.wolfram.com", "functions.wolfram.com", "reference.wolfram.com", "terrytao.wordpress.com",
                      "rjlipton.wordpress.com", "gilkalai.wordpress.com", "windowsontheory.org", "www.mathworks.com", "mathworks.com", "de.mathworks.com", "ch.mathworks.com")
def allowed(domain, url=None):
    host = (urlparse(url).netloc.lower() if url else "") or ""
    if host.endswith(ALLOW_HOSTS_SUFFIX): return True
    if domain and domain.lower() in ALLOW_DOMAINS:
        if domain.lower() == "artofproblemsolving.com": return False
        if domain.lower() == "wikipedia.org" and "action=" in (url or ""): return False
        return True
    if domain == "artofproblemsolving.com" and url and "/wiki/index.php" in url and "title=" in url and "diff=" not in url and "oldid=" not in url: return True
    if domain == "brilliant.org" and url and "/wiki/" in url: return True
    return False
