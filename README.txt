JARVIS REGRESSION TESTS
=======================
Checks that cleaning, the rule-based answers, the safety guards and the layout handling still give the
right answers after any change to jarvis.py. It does NOT need Ollama: the language model is replaced by
scripted answers, so only Jarvis's own code is tested.

Run (from this folder):
    python run_tests.py            all checks (about 1-3 minutes)
    python run_tests.py --fast     skips the slow model-fitting checks

jarvis.py is looked for in this folder and up to three folders above it. To test another copy:
    PowerShell:       $env:JARVIS_PY = "C:\path\to\other_jarvis.py"
    Command Prompt:   set JARVIS_PY=C:\path\to\other_jarvis.py
    then:             python run_tests.py

Every check prints PASS or FAIL. A FAIL names what differed. Nothing in C:\Jarvis is touched: the tests
run on a temporary copy of the data in your temp folder.

Adding a new check after a new failure: copy any @test block in run_tests.py, load your file with
load("file.csv"), and assert the answers you know are right.

Chart checks: the interactive page's drop-downs are also exercised with Node.js if it is installed (https://nodejs.org).
Without Node the other chart checks still run and the tests print a note.
