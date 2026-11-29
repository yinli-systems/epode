"""Heuristic defect flags for structured problems (stripped formulas / truncated statements)."""
import re
_BLANKS = re.compile(r"\n[ \t]*\n[ \t]*\n[ \t]*\n[ \t]*\n")
_INCOMPLETE = re.compile(r"(?:then|prove|show|verify|find|determine|compute|calculate|that|if|where|by|is|are|the|of|and|for)\s*[:.]?\s*$", re.I)
_IMG = re.compile(r"!\[\]\(|mathpix")
_RUBRIC = re.compile(r"\n(?:Evaluation|Grading|Scoring|Marking scheme|Criteria)\b[.:]|points for a (?:correct|complete)", re.I)
_PHYS = re.compile(r"resistor|voltage|ammeter|voltmeter|piston|capacitor|magnetic|thermodynamic|refractive|\blens\b|ideal gas|joule|\bcurrent strength|\bcalorimeter", re.I)
_TRAIL_HEAD = re.compile(r"\n#{1,4} \d+(?:\.\d+)*\.? [A-Z][^\n]{0,60}\s*$")
def qa_defect(problem, solution, answer=None, qtype=None):
    if _IMG.search(problem) or _IMG.search(solution): return "image_link"
    if _RUBRIC.search(solution): return "grading_rubric"
    if _PHYS.search(problem): return "physics"
    if _TRAIL_HEAD.search(solution): return "trailing_heading"
    if _BLANKS.search(solution) or _BLANKS.search(problem): return "blank_runs"
    if _INCOMPLETE.search(problem.strip()) and not problem.strip().endswith("?"): return "problem_incomplete"
    if len(solution.strip()) < 60: return "solution_short"
    if solution.lstrip().startswith("## Variant") : return "variant_stub"
    return None
