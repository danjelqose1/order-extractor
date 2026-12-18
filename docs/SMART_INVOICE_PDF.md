# Smart Invoice PDF

## Print from Documents

Choose **Print Enhanced** beside **Print** on a linked Telegram file or in its preview. The browser opens the latest saved priced PDF for the current order revision and requests printing. Manual prices and positions are preserved. If the browser blocks printing, use **Open priced PDF in viewer**. Regular **Print** still opens the original.

If the order has changed or has no saved invoice, the app prepares a new one. It saves and prints a complete invoice automatically. If figures, rates or placement need review, the editor opens first. To update the layout or prices of a previously saved invoice, generate a new version from Orders.

## Price an order

1. Select **Orders → Actions → Generate Invoice PDF**. The platform matches prices, reads the original PDF, fits the calculations and opens **Ready to print**. Each distinct composition receives one calculation covering all its pieces. Multiple groups also get a total on the last page.
2. Select **Print** or **Download PDF** to save the displayed version and open the PDF viewer or download the file. In the viewer, print at actual size on the original paper size. **Save PDF** also works independently. A **Priced PDF** badge links the order to its saved copies through the same action.
3. If a price or area is missing, answer the question in the editor. A mismatch or an uncertain placement requires review. Select **Generate PDF** to finish. **Edit** is also available for optional changes. New customer rates default to **Remember this price for future orders**. Uncheck it for a one-off quote. Replacing a saved price requires selecting the checkbox.
4. In the editor you can override m², enter a positive charge or negative discount, and choose whole lek or hundredths. Each product is rounded half up before summing. Select **Place** and click clear space, or drag a calculation to move it. A manual adjustment requires a position for the revised total.

## KELI pricing

Use **Orders → Smart Invoice PDF · KELI price settings** below the order list to import the 26 assemblies from `backend/keli_prices.py` and a CALDO supplement. Enter one assembly and rate per line, separated by a space, plus a line with CALDO and the supplement. The protected import verifies all entries and keeps existing prices. CALDO adds the configured supplement to the matching standard rate unless a specific warm-edge override is saved. The confirmed 3/3, 3/3.1 and 33.1 laminate spellings match for F, SANT and LOWE. The glass sequence, coating, spacer thickness and conflicting stated package thickness remain distinct.

The matcher recognizes the KELI document format, exact KELI customer names and KELI identifiers in the PDF header. This supports orders whose CLIENTE field contains an end customer. KELI rates are never offered to unrelated customers. For a missing KELI combination, Smart Invoice adds the individual pane and normal spacer prices from the factory catalog, using the KELI-specific 4 Satinato rate. Every pane and every spacer is counted, including mixed widths and repeated panes. Each CALDO spacer adds the stored supplement once. Saved prices take priority. The preview shows the component arithmetic. Unknown components and missing supplements require input. Saving, downloading or printing a new calculated rate remembers it for KELI only. Previewing alone leaves the price list unchanged.

Approved spacer edits take precedence over an older package thickness or PDF heading. The preview shows the approved composition used for pricing. A unique matching PDF heading with the same panes, coatings and warm-edge positions can still locate the calculation. The original PDF and production order remain unchanged. Conflicting package thicknesses on unapproved orders still need review.

If the PDF is unavailable, check the source order. Image uploads and text-only orders have no PDF to annotate. Missing quantities must be corrected in the order. A crowded page, dark scan or ambiguous label can prevent automatic placement. Choose clear space on another page or a smaller size. The backend rejects collisions even for manual placement. A scan can contain faint marks that require visual review.

## Data and deployment

Deploy the FastAPI backend and the matching static files together. Existing PyMuPDF, Pillow, OpenAI and SQLAlchemy dependencies suffice. Startup creates two additive tables through the existing database initialization in `backend/db.py`.

- `smart_prices` uses the normalized assembly and customer name as a composite key. Empty customer means general. Matching preserves pane order, laminate code, coating, spacer width and warm-edge distinctions. Price rules are separate from the formal invoice catalog because that register uses component pricing and whole-register saves.
- `priced_pdfs` stores order ID, preview and save times, a pricing and placement snapshot, final total and PDF bytes. Unsaved previews expire after one hour and are purged on the next preview. Saved copies remain until the extracted order is deleted. Include the database in backups and allow space for each PDF. Saving checks the source version and the previously displayed rate before replacing a rule.

The existing platform session protects `/orders/{order_id}/smart-pdf` and its subroutes. The factory boundary is the deployment's private `DB_DIR`. Use independent databases and session credentials for separate factories. The shared browser session provides no individual operator name. Saved copies are scoped to their order. There are no changes to accounting, order status, Processing, labels, Fletë Dalje or Perfect Cut.

`backend/smart_invoice.py` reads the original extraction and stored rows. Recognized KELI subtotal lines are matched to groups by description and piece count. A single group can use the declared order total. Otherwise the editor identifies the summed extracted row areas. Geometry uses millimetres and quantity independently. A difference explained by per-row rounding is displayed without blocking the stated total. Unexplained discrepancies require review. Live quotes use the displayed inputs. Preview rereads the stored values and applies only explicit overrides.

`backend/smart_pdf.py` uses the original page content and adds embedded blue italic text. Pages are rendered on demand for the editor and final preview. Placement uses displayed page coordinates and checks text, widgets, annotations, rendered ink, margins and other calculations. Preview images stay in a bounded in-memory cache while the editor is open.

The authenticated `POST /orders/{order_id}/smart-pdf/generate` route automatically requests placement and font size through the existing server-side OpenAI client. It sends relevant rendered pages, group descriptions, quantities, areas and candidate positions. It validates the returned coordinates and font size against the rendered page and actual glyph measurements. A recent successful AI layout can be reused for the same order version and rates. Set `OPENAI_API_KEY` for that option. Letterhead recognition and layout use `gpt-6.2-sol` through the Responses API. On KELI tables the renderer tries 18 pt directly below each glass description, including wrapped thickness lines. Short sections can use space alongside the subtotal. The renderer checks the available space within each section before reducing the size. Suggestions cannot change prices or order figures. If vision is unavailable, a safe text-layer match can still produce a print-ready PDF. Otherwise the application requests placement.

## Local checks

Run `.venv/bin/python -m pytest -q tests/test_smart_invoice.py`. For the Chrome check, use three terminals at the repository root with Playwright available to Node. Use the same disposable code in the second and third terminals.

```sh
.venv/bin/python -m http.server 5500 --bind 127.0.0.1 --directory docs
PLATFORM_TEST_CODE=local-qa-only .venv/bin/python tests/smart_invoice_qa_server.py
PLATFORM_TEST_CODE=local-qa-only node tests/test_smart_invoice_browser.cjs
```

The QA server creates a temporary database and a synthetic 11-piece order. The browser test checks direct printing without any manual input, then a manual price override, dragging, preview, save, download, print viewer and Orders badge. Inspect `/tmp/smart-preview.png` for the blue calculation below the glass description. Check the actual factory browser and printer before rollout.
