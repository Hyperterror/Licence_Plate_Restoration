# Licence-plate legibility study: instructions

Thank you for taking part. The study takes about 15 minutes.

## What you will do

1. **Get your form.** The coordinator gives you one form letter: A, B or C.
2. **Open the answer sheet.** Open `answer_sheet.csv` in a spreadsheet program. Keep only the rows
   of your form; there are 30.
3. **Look at each image in order.** For each row, open the image named in the `image` column. The
   images are in the `images/` folder.
4. **Type what you read** in `your_reading`.
   - Use capital letters and digits only. Do not type spaces, dots or dashes.
   - Some plates start with a Chinese character. You may skip it; it is not scored.
   - If you cannot read a character, type `?` in its place.
   - If you cannot read anything, leave the cell empty.
5. **Rate your confidence** in `confidence` on a scale of 1 to 5:
   - 1 means a pure guess;
   - 5 means certain.
6. **Rules.**
   - Take as long as you need, but look at each image **once**: do not go back and change earlier
     answers.
   - Do not zoom beyond 200%.
   - Do not use any image editing.
7. **Return the sheet.** Save it as `responses/<your initials>_<form>.csv`, for example
   `responses/AB_A.csv`.

## Notes for the coordinator

- **Forms.** Assign forms in rotation (A, B, C, A, ...) so that each form gets the same number of
  participants.
- **Content of a form.** Each form shows every plate exactly once, in one of three versions:
  unrestored, or one of two restorations. The versions are rotated across forms.
- **The key.** It is in `human_study_key/answer_key.csv`. Do not give it to participants.
- **Scoring.** Score the returned sheets with:

  ```
  python -m experiments.score_human_study
  ```

  The scoring uses the same rules as the OCR benchmark:
  - character accuracy is 1 minus the edit distance divided by the length of the truth;
  - CCPD plates are scored on their last 6 characters, with the same O→0 / I→1 format rule.
- **Images.** They are the exact images the OCR read, enlarged 2× by pixel replication. The grey
  frame around each plate is padding and carries no information.
