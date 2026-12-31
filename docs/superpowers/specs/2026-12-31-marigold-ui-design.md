# Web page: marigold (31 Dec 2026)

## Intent

The user: "use this skill and make the UI/UX amazing ... with exceptional styling" (skill: ui-ux-pro-max, MIT). The page
of 29 December works well but looks plain: grey-blue panels, one flat yellow bar, five equal boxes on the start page,
code without colours, lists instead of documents you recognise.

## What came from the skill, and what did not

Taken: its style "AI-Native UI" (little chrome, one accent, the message box always in reach, answers that differ from
questions, context cards, an indicator while it thinks) and its rule list: contrast 4.5:1, focus rings, targets of 44 px for
main actions, spacing in steps of 4 and 8, shared motion times, exits faster than entrances, only transform and
opacity move, one main action per screen, figures of equal width, empty states with a next step.
Not taken: its colours for AI products (violet and cyan: every AI page looks like that), its landing-page layout, Inter, web
fonts from Google and GSAP (the page loads nothing from the internet).

## Idea

The page already had one colour with a meaning: marigold = "look here". Now the flower itself is the sign of the assistant.

- **The bloom** is the logo, stands large behind the greeting, and **opens petal by petal while the assistant thinks**. A small
  one marks each answer. It is drawn from code (SVG paths), no picture.
- Colours come from the plant: petals (gold to orange), leaf (greens for calm surfaces and for "done"), earth at night (dark).
- Type: Anek, very wide for headlines. Code gets its own letters (JetBrains Mono, OFL, 40 KB, from this laptop).
- Only one loud place per screen. No decoration that keeps moving: the graphics card belongs to the model.

## What changes for the user

| Place | Before | Now |
|---|---|---|
| Start | five equal boxes, message box at the bottom | greeting with the saved name, message box in the middle, starters below; it glides down with the first message |
| Send | always the same | grey while there is nothing to send, marigold when there is |
| Waiting | a highlighted word | the bloom opens petal by petal, steps below |
| Code | one colour | comments, texts, numbers, keywords and names in colours (`highlight` in format.js, no package) |
| Web sources | a list | cards; pointing at a number in the text lights up its card |
| Email or letter | white sheet | a sheet with an airmail edge |
| A long answer | Copy | Copy, "Save as PDF", "Save as Word" (they send the words the app already understands) |
| Documents | rows | pages you recognise by type: a table looks like a table |
| Activity | grey rows | coloured signs by kind, filter |
| Light or dark | follows the laptop | the same, or fixed with a switch |
| Sidebar | always there | can be folded away on a wide window |

## Rules kept

Strict Content-Security-Policy, never `innerHTML`, no inline script or style (`theme.js` is its own small file so that the page
doesn't flash in the wrong colours), all words the tests rely on, approvals focus the question and not a button.
The saved name comes from this laptop's memory and only goes to this page.
