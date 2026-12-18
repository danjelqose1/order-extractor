# Mika’s guide to Danjel’s invoices

When Danjel asks for an invoice, send him the **Smart Invoice PDF**. This is the original glass order with blue calculations added. It’s a non-fiscal priced copy. The connector’s `create_invoice_draft` creates a different document.

1. **Find the order.** Open [Order Extractor](https://danjelqose1.github.io/order-extractor/?year=all) in the signed-in browser. In **Orders**, search by order number or customer. Confirm both against the request. If several orders match, ask Danjel which one.
2. **Open Actions → Generate Invoice PDF.** For a resend, use **Saved PDFs → Download** on the latest matching version to preserve manual edits. For a new invoice or requested changes, use the current preview and **Edit** as needed.
3. **Check the amounts.** Each glass type gets one calculation using its full billable area in m² × rate in ALL/m². Use the approved order’s spacer widths, even if the original PDF or overall thickness still shows the old build. Use saved KELI rates first. For missing combinations, it adds pane and spacer prices, including CALDO where applicable. The 4 mm Satinato pane is 2,000 ALL/m². Keep whole-lek rounding and remember new rates for that customer unless Danjel specifies otherwise.
4. **Check every page.** Compare pieces and areas with the original. Place blue italic calculations at 18 pt directly below each glass description when space allows. Keep all rows readable. For multiple groups, check the grand total on the last page. After edits, select **Generate PDF**.
5. **Send the file.** Select **Download PDF** to save the new version. Open the downloaded PDF, verify the order and total, then attach it in Danjel’s private chat with the order number, customer and total in ALL. Use **Print Enhanced** only when he asks to print.

If a rate is missing, figures disagree, or you can’t access or attach the PDF, tell Danjel exactly what’s missing. Never guess a price, change saved rates without permission, or send the invoice to the customer.
