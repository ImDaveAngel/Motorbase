BIKEBASE - Motorbike Photo Database
===================================

START:     double-click start.bat  (opens http://localhost:5000)
PHOTOS:    Starts in C:\Users\Admin\Desktop\BW Motorbikes. To use a different folder, click
           "Change folder..." at the top of the page: Browse... opens a normal Windows folder
           window, or type/paste a path (pasting from Explorer's "Copy as path" works).
           The app remembers the last folder you chose, and keeps a Recent list.
           Sub-folders are included. (A folder given on the command line, e.g.
           python app.py "D:\Other\Folder", overrides the remembered one.)
EDITING
-------
Your original photos are NEVER changed. Every edit is saved automatically, in the same folder,
as   <filename>_Edited.<same file type>   (e.g. ph006.jpg -> ph006_Edited.jpg).
 * Further edits build on that edited copy and update the same file.
 * A photo's card shows its edited version, with an "edited" badge, and the untouched original
   sits right beside it (dashed border, "original" badge). Untick "Originals beside edits" at
   the top to hide the originals. Click either one to view it full size; in the viewer press O
   (or the Show original / Show edited button) to flip between them at the same zoom.
 * Close and reopen the app and your edits are still there.
 * Undo last edit steps back through this session's edits (it can put the earlier
   edited file back exactly as it was).
 * If a file with that name already exists and wasn't made by this app, you're asked first.

REMOVE SCRATCHES AND DUST
-------------------------
Gentle by design. Run it again and again (4 or 5 times is typical): each run is slightly more
thorough than the last, and every run "jiggles" its settings randomly, so each pass picks up NEW
marks instead of re-treating the same ones. It leaves lettering, race numbers, kerbs, road
markings, brickwork and foliage alone, skips marks that don't clearly stand out from what's
around them, and the message tells you when there's nothing more it can safely clean.
Undo steps back one pass at a time. (Passes stop getting stronger after the 5th.)

SPOT REMOVER (in the full-size viewer only)
-------------------------------------------
Open a photo, then press S or click "Spot remover" at the bottom. The mouse pointer becomes a small
circle (about 5 pixels across). Click a dot and it is filled in from the pixels around it, with the
film grain put back so it blends in. Scroll to zoom in close first for the best aim.
 * [ and ] make the circle smaller / bigger.  Drag to pan.  S (or the button) switches it off.
 * Click as fast as you like - clicks are queued.
 * Ctrl+Z undoes the last spot (one at a time). Spots are saved into the _Edited file as you go.
 * Not available while looking at the untouched original.

PRINT
-----
Right-click > Print... (below Colourise) first shows a print preview of the photo on an A4 page,
where you choose Colour or Black and white (B&W photos start on Black and white) and the page
orientation (Automatic fits the photo). Click Print... and the standard Windows print window opens:
pick the printer, then Preferences for paper, quality and so on, set copies, and print.
 * Black and white sends a true greyscale picture, so it prints in greys whatever the printer does.
 * Printer-specific wording such as "Off / Grey / Black ink only" is the printer driver's own
   (inside Preferences) and can't be renamed by this app. "Off" there means normal colour.
 * The photo printed is exactly what you see (edited if edited), fitted to the page.
 * If the Windows window can't be opened, the browser's own print window is used instead.
   (Windows printing uses print_image.ps1, which must stay next to app.py.)

TELL ME WHAT YOU WANT...  (right-click menu, below Colourise)
-------------------------------------------------------------
Type, in plain English, any change you'd like made to the photo - "remove the signpost behind the
riders", "make the sky overcast", "brighten the rider's face" - and press Make the change (or
Ctrl+Enter). Gemini (your gemini_key.txt) makes a new version, which takes the place of the current
picture and is saved in the _Edited file. Your original is never touched.
 * To see what changed, flick between the two with the "Show original / Show edited" button in the
   viewer (or press O), or look at the original and edited cards side by side in the grid.
 * Undo brings the previous picture back. Your last few requests are listed in the box to reuse.
 * It is an AI redraw, so results vary; the wording matters, and it can change more than you asked.
   If it isn't right, Undo and try different words. The AI's picture can come back at a slightly
   different size from the original (the message tells you).
 * JUST AN AREA: in the full-size viewer, the box also offers "Just an area I'll mark on the photo". Type
   your request, click Make the change, then drag a box on the photo (a little generous is best) and click
   Make the change again. Only inside the box is changed - everything outside it stays your ORIGINAL pixels,
   exactly, with all their grain and detail. The AI is shown the area plus some surroundings so the result
   matches; the edge is softly blended. Small boxes give the sharpest results. A black and white photo stays
   black and white. Esc cancels. This is the best choice for an archive photo: use "the whole picture" only
   for broad changes such as the sky or the mood.
 * Photos are sent to Google for this step. Usage may be billed to your Gemini account.

CROP (in the full-size viewer only)
-----------------------------------
Press C, or click "Crop" at the bottom. Drag on the photo to draw a box (everything outside it is
darkened). Drag the box's edges or corners to adjust it, or drag inside it to move it; the bar at the
top shows the size in pixels. Scroll to zoom for precision (the box stays on the same part of the
photo); hold Shift while dragging to pan. Click Crop (or press Enter) to apply - it is saved into the
_Edited file and Undo brings the full picture back. Cancel (or Esc) leaves the photo alone. "Select all"
starts from the whole picture. A good partner for Rotate: turn the photo, then crop away the corners.

ROTATE (in the full-size viewer only)
-------------------------------------
Open a photo and press R, or click "Rotate" at the bottom. A crosshair appears on the photo and a
control bar at the top.
 * Drag the crosshair anywhere - that becomes the centre the photo turns around (double-click the
   crosshair to put it back in the middle). You can still scroll to zoom and drag the photo to pan.
 * Set the angle with the slider, the -1 / -0.1 / +0.1 / +1 buttons, by typing a number, or with the
   Left / Right arrow keys (hold Shift for whole degrees). Plus = clockwise. The photo turns live as
   a preview.
 * Apply (or Enter) makes it permanent in the _Edited file; Cancel (or Esc) throws it away. Undo
   works afterwards.
 * Turning a photo opens blank gaps at the edges. Gemini (your gemini_key.txt) fills ONLY those gaps
   by carrying the scene on, matched to the photo's tone and grain; every real pixel is kept as it
   was. Without a key, or if Gemini's answer doesn't line up, the gaps are filled by mirroring the
   edges and the message says so. Edit gemini_fill_prompt.txt to change the wording sent to Gemini.
 * Not available while looking at the untouched original.

DELETE
------
Original photos can NEVER be deleted from this app. To start again on a photo, right-click its
edited copy > Delete edited version. After a confirmation, the _Edited file goes to the Recycle
Bin (so you can restore it) and the photo is back to its original, ready to be edited afresh.
Needs the "send2trash" add-on, which start.bat installs automatically.

UPSCALE (Real-ESRGAN)
---------------------
Right-click > Upscale image doubles the photo's width and height using the Real-ESRGAN AI
upscaler. Each run doubles it again; Undo steps back.
 * start.bat installs it automatically the first time (it's a big download, several GB, so the
   first start takes a while). The model itself (~65 MB) downloads the first time you use Upscale
   and is kept in the "models" folder.
 * It enlarges the photo's detail but keeps YOUR photo's own colour/toning exactly.
 * With an NVIDIA graphics card it takes seconds. Without one it takes a minute or two for a
   normal scan; photos over about 4 megapixels then use a standard high-quality resize instead
   (the message tells you when that happens), as does any PC where the AI part failed to install.
 * Very large photos (over 16,000 pixels on the long side after doubling) are refused.

COLOURISE (Gemini)
------------------
1. Get a Gemini API key from https://aistudio.google.com/apikey
2. Create a text file called   gemini_key.txt   in this folder containing ONLY the key.
3. Restart start.bat. Right-click a black & white photo > Colourise.

Notes
 * Uses your Kodachrome 64 prompt. Edit gemini_prompt.txt to change the wording
   (delete the file to go back to the built-in version).
 * Model: gemini-nano-banana-2.1. If Google renames it, put the new name in gemini_model.txt
   (see https://ai.google.dev/gemini-api/docs/image-generation).
 * Gemini redraws the whole picture, which can soften detail or alter numbers. So the app
   takes ONLY THE COLOUR from Gemini's result and applies it to your original photo's
   lightness. Your grain, focus, contrast and race numbers stay exactly as scanned, and the
   colour is edge-guided so it cannot bleed.
 * If Gemini changes the framing or its version doesn't line up with your photo, the app
   refuses it and says so - just try again (results vary run to run).
 * Photos are sent to Google for this step only. Usage may be billed to your Gemini account.
 * No key? Colourise falls back to the local DDColor model if you ran install-colourise.bat.

FASTER UPSCALING WITH AN NVIDIA GRAPHICS CARD
---------------------------------------------
If Upscale image is slow and your graphics card in Task Manager stays near 0%, the processor-only
PyTorch is installed. Close Bikebase, double-click install-gpu.bat (big download), then start Bikebase again.
The message after an upscale says whether your graphics card or the processor was used.

SATURATION (full-size viewer, colour photos only)
-------------------------------------------------
Click Saturation in the viewer's bottom bar. Slide to make the colours more or less vivid - the picture
changes live as you slide (100% = as it is, 0% = black and white, above 100% = more vivid). Click Apply
(or press Enter) to keep it; Cancel (or Esc) to leave the photo alone. The button is greyed out for black
and white photos (Colourise them first). It never touches your original.

USE GEMINI AI TICK BOX
----------------------
At the top of the page, "Use Gemini AI". Untick it and nothing is ever sent to Gemini.
Upscale image (AI), Colourise (AI) and Tell me what you want... (AI) are greyed out in the right-click menu.
Rotate still works (gaps are filled by mirroring the edges instead of by AI). Your choice is remembered.
The yellow status messages now appear at the top of the page, just under the header.

B&W OR COLOUR?
--------------
Bikebase decides automatically by measuring how much colour is in the picture (toned sepia/blue
prints count as B&W). If it gets one wrong, right-click the photo and choose "This is really a colour
photo" / "This is really a B&W photo". That only changes the label and which tools are offered (Colourise,
Saturation) - the picture itself is never touched. Your choice is remembered; choose it again to undo.


IDENTIFY...  (right-click menu)
-------------------------------
Asks an AI to identify the vehicle, race number, rider/driver, passenger, event and year, with a
confidence and a reason for each. Correct anything in the panel and tick "Correct"; checked items
are kept if you ask the AI again.

Which AI:
  * openrouter_key.txt next to app.py (a FREE key from openrouter.ai/keys) -> free OpenRouter
    vision models. Works even when "Use Gemini AI" is unticked. 50 a day free, or 1,000 a day
    once $10 of credit has ever been bought on the account.
    Optional: openrouter_models.txt, one model id per line, to choose the models (default openrouter/free).
  * otherwise Gemini (gemini_key.txt), only when "Use Gemini AI" is ticked.
    Optional: gemini_identify_model.txt to choose the model (default gemini-flash-latest).

Where it's saved:
  * "Motorbase info.json" in the photo folder (a record of every photo's details).
  * The _Edited copy's file details (Windows: right-click > Properties > Details: Title, Subject,
    Tags, Comments). If there's no edited copy yet, an exact copy of the original is made.
    The original file is never changed. JPG and PNG only.
