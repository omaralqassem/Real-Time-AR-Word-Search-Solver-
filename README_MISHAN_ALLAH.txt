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
q/Esc exits
