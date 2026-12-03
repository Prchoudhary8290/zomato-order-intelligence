# Few-Shot Grounding Examples

## Example 1 (Supported Policy Query)
- **Question:** What happens if an order arrives late?
- **Retrieved Context:** `[POL-01] Late delivery compensation or voucher eligibility depends on actual delay beyond promised ETA and order status.`
- **Grounded Answer:** According to `POL-01`, compensation or voucher eligibility for a late order depends on the actual delay beyond the promised ETA and the order's status.

## Example 2 (Unsupported / Missing Policy Query)
- **Question:** Do you guarantee a 100% cash refund for every cancelled order regardless of preparation stage?
- **Retrieved Context:** `[POL-04] Cancellation refund eligibility depends on order acceptance/preparation stage and payment method.`
- **Grounded Answer:** The retrieved policy (`POL-04`) states that cancellation refund eligibility depends on the order acceptance/preparation stage and payment method; it does not guarantee a blanket 100% cash refund in all stages.
