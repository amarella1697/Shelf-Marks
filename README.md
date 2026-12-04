# Shelf Marks

**Thesis:** Everyone assumes that when an AI chatbot stamps footnotes or call numbers (like `[#92]`) onto its sentences, those sources actually back up its claims—and that if the chatbot gets things wrong, better search and stricter prompts will fix it. *Shelf Marks* tests both assumptions and turns verifying an AI answer into a physical library check.

---

## What "shelf marks" are

In an old closed-stack library where visitors aren't allowed to wander the aisles, every book has a **shelf mark** (a call number printed on its spine). To check a fact, you hand a **request slip** with that number to the desk, and the librarian pulls that exact volume from the shelf so you can read what it really says.

Here:
- **The "books" are 161 class entries ("fragments"):** Each entry (`#1` through `#161`) holds a quotation from an article or video plus a student's own commentary ("annotation").
- **The chatbot's `[#92]` citations are the "shelf marks":** Our class built a local retrieval-augmented generation (RAG) chatbot (`nomic-embed-text` + `llama3.2:3b`) that searches those 161 entries to answer questions and stamps bracketed `[#id]` numbers into its sentences.

Like Jonathan Basile's interactive *Library of Babel* (inspired by Jorge Luis Borges' 1941 story), where every possible book has a formal hexagon/wall/shelf address even if nothing meaningful is stored inside, a chatbot's `[#id]` citation looks like proof that the source says what the sentence claims.

---

## How the exhibit works

1. **The Shelf:** All 161 fragments appear at the top as colored book spines. The 5 entries handed to the chatbot stand taller, and the ones it cited pull forward.
2. **Pulling the Slip (Act I — Nov 20 Baseline):** You pick a question, click any highlighted sentence in the chatbot's answer, and pull its request slip to compare the sentence against the actual student quote and annotation:
   - **Blue (`FOUND`):** The fragment actually says this, and the right student gets credit.
   - **Yellow (`PIECED`):** Partly in the fragment, partly stretched or stitched together.
   - **Pink (`MADE UP`):** The `[#id]` call number points to a real fragment, **but the fragment does not say what the chatbot claims** (for example, on `#92`, the AI credited the student with arguing the reverse of what he wrote).
   - **White (`NO MARK`):** No `[#id]` number at all—a claim you cannot check without reading the archive yourself.
3. **"We Tried to Fix the Catalog" (Act II — Nov 29 `fixes4` Re-run):** After fixing source-title indexing (`70% → 100%` on source retrieval), adding a `0.65` similarity refusal gate (`83% → 100%` unanswerable refusals), and fusing student names with `[#id]` in the prompt (`78% → 89%` gold citation precision, `0%` leaked IDs), the engineering bugs went away—**yet the deeper problem remained:**
   - On `T07` (measuring emotion), even with all 5 right fragments handed over, `llama3.2:3b` still dropped every `[#id]` shelf mark and swapped three classmates' arguments (`Colleen` / `Zander` / `Arvind`).
   - On `L04` (1960s therapist chatbot), the `0.65` gatekeeper that blocked off-topic hallucinations also locked out a real archive entry (`0.623 < 0.65`).
   - On `L01` (alarm clock), tightening the rules collapsed the entire answer to bare `[#55]`.
4. **Dot Map & "Look Up Your Own Fragments":** A 2D t-SNE map plots all 161 fragments by embedding similarity, and contributors can look up whether the chatbot ever read their entries—or spoke in their name without citing or reading them accurately.

---

## Files

- `build_data.py` — builds the exhibit JSON and headline metrics from benchmark outputs (`answers.jsonl` + `fragments.jsonl`).
- `extras.py` — computes the 2D embedding map (`t-SNE`) and per-contributor usage statistics.
- `template.html` — page template injected with `data.json` by `build_page.py` to generate static `index.html`.
