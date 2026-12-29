# Questions about pictures (29 Dec 2026)

## Intent

The user: "can we use the 986mb model for images and ask about them in our chat bot", then "yes build the
picture feature". They want to attach a photo or a screenshot (a bill, a marks table, a letter) and ask
about it, on the laptop only.

## What was tried first (Gemma 4 E2B QAT, the same build as on the laptop)

| | Gemma alone | Tesseract's text + Gemma |
|---|---|---|
| Bill, "how much did the dal cost?" (296.00) | 580 | 296.00, also from a tilted, noisy photo |
| Bill, total and items | right total, wrong sums | right |
| Marks table | - | right |
| Telugu letter in a screenshot | right | right |
| Download screenshot | wrong name and speed | right names and sizes, missed the time left |

So a program that only reads text gives the letters and numbers, and the model answers.

## Design

- **Attach** (web page): a button, paste or drop. One picture per message. In the terminal and on the page a
  picture file in Downloads or Documents can also be named: "what is in Downloads/bill.jpg".
- **Safe input:** PNG, JPEG or WebP, at most 15 MB and 50 megapixels, opened by Pillow and written again:
  what is kept is only pixels (no location or other metadata, nothing hidden behind the picture).
- **Kept** in `data/pictures/` (random name), so follow-up questions and the page can show it; removed with
  the conversation. A picture that is attached but never sent stays in memory only.
- **Text:** Tesseract (Ubuntu package, Apache-2.0, about 5 MB with Hindi and Telugu): dark pictures inverted, tilted
  ones straightened, the language with the best confidence, words it isn't sure of left out.
- **Answer:** the picture and the text go to Gemma (`ASSISTANT_PICTURE_MODEL`). Without Gemma the first model
  answers from the text alone; without Tesseract Gemma answers and the reply says numbers are unsure.
- **Checks by code:** a sentence with a number that isn't in the text is left out. The text that was read is
  shown below the answer, so the user can compare.
- The picture is untrusted: its text goes through `clean_untrusted` and is marked as data; the picture agent
  has no tools.

## Changes while building

- An Excel sheet from a bill is built by code from the word positions (the 4B model put everything into one cell).
- Tesseract runs with one thread and two layouts: see CLAUDE.md, "Questions about pictures".
- "Save this as a Word document" keeps the text word for word.

## Approaches considered

| | Trade-off | |
|---|---|---|
| Tesseract + Gemma | exact text, small, offline | **chosen** |
| Gemma alone | nothing to install, wrong numbers | rejected |
| EasyOCR or PaddleOCR | better on odd photos; needs PyTorch or Paddle (1-2 GB) | rejected |

## Not included

Several pictures in one message, handwriting (Tesseract can't), making or editing pictures, recognising people.
