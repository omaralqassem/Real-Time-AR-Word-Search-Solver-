Live camera:
python -m rtws --source 0 --words words.txt

Mirrored webcam: 
python -m rtws --source 0 --words words.txt --mirror

Video file / image folder: 
python -m rtws --source snapshots --words words.txt

freepath 
python -m rtws --source 0 --words words.txt
python -m rtws --source 0 --words words.txt --freepath
python -m rtws.free_path


Hotkeys: 
d toggles debug windows (Warped Grid + Pipeline Status)
r resets tracking
p pauses
s saves a screenshot
e for saving a low-confidence report (top 5 words)
g t3 summary for the solution
c to save the image photo
q/Esc exits


B1 - Arabic letters support (28 isolated letters, right-to-left words):
python -m rtws --source 0 --words words_ar.txt
python -m rtws --source 0 --words words_ar.txt --lang ar --freepath
(--lang auto is the default: Arabic is used when the words file contains Arabic letters, UTF-8)
Print the sheet:   python -m rtws.arabic      -> arabic_puzzle/puzzle_ar_01.png (+ _solution.png, _truth.json) and words_ar.txt
Benchmark:         python -m rtws.arabic --bench   -> b1_benchmark_results.json + b1_results/confusion_*.png
Tests:             python -m unittest discover -s tests -v

How a letter is read (rtws/arabic.py):
1) Connected Components split the cell into BODY (biggest component) + DOTS (the small ones). The body is matched with
   Template Matching (NCC): ب ت ث have the same body, so this step only gives the letter group.
2) The number of dots and their place (over / under the body) pick the final letter (table DOTS in arabic.py).
   Top-3 Candidates + confidence are still returned, so Tolerant Search / Confusion Matrix / Low-Confidence report work as before.
Words: tashkeel and tatweel are dropped; أ إ آ -> ا, ة -> ه, ى -> ي ... (the grid has the 28 isolated letters).
Measured (b1_benchmark_results.json, synthetic grids, cell 32 px): Arabic 82% vs English 100%; without the dots step Arabic gets 62%.
Main Arabic errors: dots that touch each other or the body (ت->ف, ش->س, ث->ف, ق->ن) and د->ر. Smaller cells / blur make it worse.
Needs Pillow (draws Arabic text, renders the templates); it comes with matplotlib.
