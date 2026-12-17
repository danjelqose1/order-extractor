# Smart Invoice PDF

## Price an order

1. Open **Orders → Actions → Generate Invoice PDF**. The left pane shows the stored original. The right pane groups matching compositions across the order. A repeated composition receives one calculation covering all its pieces.
2. Check the glass, quantity, stated area and rate. Enter a missing price in ALL/m². A customer rate takes precedence over a general rate. Changing a value applies to this document only unless you select **Remember this price for future orders** and a scope. The editor shows any price that saving will replace. No rates are seeded.
3. Check warnings against the original. Use **Override m²** for a verified exception. Enter a positive charge or a negative discount in ALL. Choose whole lek or hundredths. The server rounds each product half up, sums the rounded lines and applies the adjustment. A negative final total is rejected.
4. Review the positions. Select **Place** beside a group, change page if necessary and click the start of the calculation. Drag to adjust. Size is in PDF points. Multiple groups or an adjustment require space for a total too. **Suggest missing positions with AI** is optional. If no placement is offered, position the calculation manually.
5. Select **Preview PDF** and review every affected page. The dashed placement guides disappear. Use **Edit** to correct mistakes. **Save priced PDF** saves the exact preview and any selected prices together. **Download** retrieves the PDF. **Print** opens it in the browser PDF viewer. Use actual size and the original paper size. If pop-ups or PDF viewing are disabled, open the downloaded file locally.
6. **Priced PDF** marks orders with saved copies. Reopen the action to print older revisions or create another revision with current rates. A retry of an identical preview returns the existing copy.

If the PDF is unavailable, check the source order. Image uploads and text-only orders have no PDF to annotate. Missing quantities must be corrected in the order. A crowded page, dark scan or ambiguous label can prevent automatic placement. Choose clear space on another page or a smaller size. The backend rejects collisions even for manual placement. A scan can contain faint marks that require visual review.

## Data and deployment

Deploy the FastAPI backend and the matching static files together. Existing PyMuPDF, Pillow, OpenAI and SQLAlchemy dependencies suffice. Startup creates two additive tables through the existing database initialization in `backend/db.py`.

- `smart_prices` uses the normalized assembly and customer name as a composite key. Empty customer means general. Matching preserves pane order, laminate code, coating, spacer width and warm-edge distinctions. Price rules are separate from the formal invoice catalog because that register uses component pricing and whole-register saves.
- `priced_pdfs` stores order ID, preview and save times, a pricing and placement snapshot, final total and PDF bytes. Unsaved previews expire after one hour and are purged on the next preview. Saved copies remain until the extracted order is deleted. Include the database in backups and allow space for each PDF. Saving checks the source version and the previously displayed rate before replacing a rule.

The existing platform session protects `/orders/{order_id}/smart-pdf` and its subroutes. The factory boundary is the deployment's private `DB_DIR`. Use independent databases and session credentials for separate factories. The shared browser session provides no individual operator name. Saved copies are scoped to their order. There are no changes to accounting, order status, Processing, labels, Fletë Dalje or Perfect Cut.

`backend/smart_invoice.py` reads the original extraction and stored rows. Recognized KELI subtotal lines are matched to groups by description and piece count. A single group can use the declared order total. Otherwise the editor identifies the summed extracted row areas. Geometry uses millimetres and quantity independently. A mismatch requires review. Live quotes use the displayed inputs. Preview rereads the stored values and applies only explicit overrides.

`backend/smart_pdf.py` uses the original page content and adds embedded blue italic text. Pages are rendered on demand for the editor and final preview. Placement uses displayed page coordinates and checks text, widgets, annotations, rendered ink, margins and other calculations. Preview images stay in a bounded in-memory cache while the editor is open.

Only an explicit AI suggestion sends the displayed page and group descriptions, quantities and areas to the existing server-side OpenAI client. Set `OPENAI_API_KEY` for that option. Model selection uses `SMART_PDF_MODEL`, then `OCR_MODEL`, then `gpt-5.4-mini`. Choose a vision model supporting Chat Completions JSON output. Suggestions cannot change prices or order figures. Manual placement works without a key.

## Local checks

Run `.venv/bin/python -m pytest -q tests/test_smart_invoice.py`. For the Chrome check, use three terminals at the repository root with Playwright available to Node. Use the same disposable code in the second and third terminals.

```sh
.venv/bin/python -m http.server 5500 --bind 127.0.0.1 --directory docs
PLATFORM_TEST_CODE=local-qa-only .venv/bin/python tests/smart_invoice_qa_server.py
PLATFORM_TEST_CODE=local-qa-only node tests/test_smart_invoice_browser.cjs
```

The QA server creates a temporary database and a synthetic 11-piece order. The browser test checks the manual rate, drag, preview, save, download, print viewer and Orders badge. Inspect `/tmp/smart-preview.png` for the blue calculation below the glass description. Check the actual factory browser and printer before rollout.
