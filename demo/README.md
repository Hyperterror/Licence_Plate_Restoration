# Restoration demo

The demo runs offline from the repository. It uses only matplotlib and the local Tesseract.

**Interactive window:**

```
python -m demo.app
```

**One figure, without a window:**

```
python -m demo.app --source synthetic --plate 3 --length 8 --angle 30 --bsnr 30 --kernel true --save demo.png
python -m demo.app --source captured --plate 5 --kernel disk --save captured.png
```

**What the window lets you do:**
- Choose the source (synthetic, ccpd_base or captured) and the plate.
- Set the blur: motion half-length and angle, and defocus radius. These are ignored for captured
  plates, which are used as captured.
- Set the noise, as a BSNR in dB.
- Choose the kernel used to restore: the true kernel, the blind (cepstrum) estimate, or a disc of
  R = 4 (captured plates).
- Press **Run**.

**What each panel shows:**
- The method and its parameter: the frozen Phase 6 accuracy-best choice for that cell.
- The PSNR against the clean plate, when there is one.
- The frozen OCR's read and its confidence c.
- The outcome:
  - **correct:** exact read;
  - **honest:** wrong, with c < 70;
  - **silent:** wrong, with c ≥ 70.

TV deconvolution (Item 1) appears automatically once its module is present.
