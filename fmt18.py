"""Prompt layouts of the frontier benchmarks, shared by the milestone eval (eval_frontier18.py) and the format data
(build_bench18.py), so that what the model is taught is byte for byte what it is asked. With answer=None a function
returns the prompt the eval sends; with an answer it returns one solved item for the format data.

  comp_math   AIME / HMMT: lm-eval's minerva layout; the answer is read from "Final Answer: The final answer is $X$."
  mcq         GPQA-Diamond / SuperGPQA / HLE multiple choice: MMLU-Pro-style letters, scored on the letter after "Answer:"
  bbeh        BBEH: step-by-step answer ending "The answer is: X" (BBEH's own required prefix)
  hle_exact   HLE exact-match: short direct answer after "Exact Answer:"
  simpleqa    SimpleQA: "Question: Q\nAnswer: A"
  lcb         LiveCodeBench: LCB's code-generation layout (stdin/stdout or LeetCode starter code); the prompt ends with
              an opened python code block
  crux_out / crux_in   CRUXEval: lm-eval's description and layout (same as b17c_crux_out / b17c_crux_in)
  arc         ARC-AGI: demonstration pairs then the test input; grids as rows of digits
  ruler_*     RULER 4K: needle / multi-key / variable-tracking retrieval
"""
L = 'ABCDEFGHIJKLMNOP'
MCQ_HEADER = 'The following are multiple choice questions (with answers).\n\n'
CRUX_OUT_DESC = ("You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal "
                 "(no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, "
                 "even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the "
                 "correct output in [ANSWER] and [/ANSWER] tags, following the examples.\n")
CRUX_IN_DESC = ("You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads "
                "to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the "
                "assertion with one such input that will produce the output when executing the function.\n")
LCB_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). "
             "Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm "
             "and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n")
LCB_CALL = "### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{starter}\n```\n\n"
LCB_TAIL = "### Answer: (use the provided format with backticks)\n\n```python\n"


def comp_math(problem, solution=None, answer=None):
    p = f"Problem:\n{problem}\n\nSolution:"
    return p if solution is None else p + f" {solution}\nFinal Answer: The final answer is ${answer}$. I hope it is correct."


def mcq(question, options, answer=None):
    p = 'Question: ' + question.strip() + '\n' + '\n'.join(f'{L[i]}. {str(o).strip()}' for i, o in enumerate(options)) + '\nAnswer:'
    return p if answer is None else p + f' {answer}'


def bbeh(inp, rationale=None, answer=None):
    p = f"Q: {inp.strip()}\nA: Let's think step by step."
    return p if rationale is None else p + f" {' '.join(rationale.split())} The answer is: {answer}"


def hle_exact(question, answer=None):
    p = f"Question: {question.strip()}\nExact Answer:"
    return p if answer is None else p + f' {answer}'


def hle_mc(question, answer=None):
    """HLE multiple choice: the choices are part of the question text ("Answer Choices: A. ... B. ...")."""
    p = f"Question: {question.strip()}\nAnswer:"
    return p if answer is None else p + f' {answer}'


def simpleqa(question, answer=None):
    p = f"Question: {question.strip()}\nAnswer:"
    return p if answer is None else p + f' {answer}'


def lcb(question, starter='', code=None):
    p = f"### Question:\n{question.strip()}\n\n" + (LCB_CALL.format(starter=starter.strip()) if starter and starter.strip() else LCB_STDIN) + LCB_TAIL
    return p if code is None else p + code.strip('\n') + '\n```'


def crux_out(code, inp, out=None):
    p = f"[PYTHON]\n{code}\nassert f({inp}) == ??\n[/PYTHON] \n[ANSWER]\n"
    return p if out is None else p + f"assert f({inp}) == {out}\n[/ANSWER]"


def crux_in(code, out, inp=None):
    p = f"[PYTHON]\n{code}\nassert f(??) == {out}\n[/PYTHON] \n[ANSWER]\n"
    return p if inp is None else p + f"assert f({inp}) == {out}\n[/ANSWER]"


def grid(g):
    return '\n'.join(''.join(str(int(v)) for v in row) for row in g)


def arc(pairs, test_input, test_output=None):
    p = ''.join(f"Example {i + 1}\nInput:\n{grid(a['input'])}\nOutput:\n{grid(a['output'])}\n\n" for i, a in enumerate(pairs))
    p += f"Test\nInput:\n{grid(test_input)}\nOutput:\n"
    return p if test_output is None else p + grid(test_output) + '\n'


def parse_grid(text):
    rows = []
    for line in text.strip('\n').split('\n'):
        line = line.strip()
        if not line or not line.isdigit():
            break
        rows.append([int(c) for c in line])
    return rows


RULER_NIAH = ("Some special magic {kind} are hidden within the following text. Make sure to memorize it. I will quiz you about the {kind} "
              "afterwards.\n{context}\nWhat is the special magic {one} for {key} mentioned in the provided text? The special magic {one} for "
              "{key} mentioned in the provided text is")
RULER_VT = ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\nQuestion: Find all variables "
            "that are assigned the value {value} in the text above. Answer: According to the chain(s) of variable assignment in the text "
            "above, {n} variables are assigned the value {value}, they are:")
