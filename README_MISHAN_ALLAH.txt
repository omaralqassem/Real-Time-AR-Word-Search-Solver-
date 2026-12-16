Live camera:
python -m ar_wordsearch --source 0 --words words.txt

Mirrored webcam: 
python -m ar_wordsearch --source 0 --words words.txt --mirror

Video file / image folder: 
python -m ar_wordsearch --source snapshots --words words.txt

Hotkeys: 
d toggles debug windows (Warped Grid + Pipeline Status)
r resets tracking
p pauses
s saves a screenshot
q/Esc exits