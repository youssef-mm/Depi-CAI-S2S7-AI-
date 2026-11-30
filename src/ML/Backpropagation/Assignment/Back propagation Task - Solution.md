# Back propagation Task — Solution

Activation: logistic (sigmoid) σ(x) = 1 / (1 + e^-x) Learning rate η = 0.5
Inputs: x1 = 0.05, x2 = 0.10 Targets: 0.01, 0.99

---

## Forward Pass

**1) Total net input for h1**
net_h1 = w1·x1 + w2·x2 + b1 = 0.15(0.05) + 0.20(0.10) + 0.35 = **0.3775**

**2) Output of h1**
out_h1 = σ(0.3775) = **0.593269992**

**3) Same for h2**
net_h2 = w3·x1 + w4·x2 + b1 = 0.25(0.05) + 0.30(0.10) + 0.35 = **0.3925**
out_h2 = σ(0.3925) = **0.596884378**

**4) Output layer**
net_o1 = w5·out_h1 + w6·out_h2 + b2 = 0.40(0.593269992) + 0.45(0.596884378) + 0.6 = **1.105905967**
out_o1 = σ(1.105905967) = **0.751365070**

net_o2 = w7·out_h1 + w8·out_h2 + b2 = 0.50(0.593269992) + 0.55(0.596884378) + 0.6 = **1.224921404**
out_o2 = σ(1.224921404) = **0.772928465**

**5) Total Error** E_total = Σ ½(target − output)²
E_o1 = ½(0.01 − 0.751365070)² = 0.274811083
E_o2 = ½(0.99 − 0.772928465)² = 0.023560026
**E_total = 0.298371109**

---

## 6) Backwards Pass

### Output layer — w5

∂E_total/∂w5 = ∂E_total/∂out_o1 · ∂out_o1/∂net_o1 · ∂net_o1/∂w5

- **How much does the total error change with respect to the output?**
  ∂E_total/∂out_o1 = −(target_o1 − out_o1) = −(0.01 − 0.751365070) = **0.741365070**
  (the E_o2 term is a constant w.r.t. out_o1 so its derivative is 0)
- **How much does out_o1 change with respect to its net input?**
  ∂out_o1/∂net_o1 = out_o1(1 − out_o1) = 0.751365070(0.248634930) = **0.186815602**
- **How much does net_o1 change with respect to w5?**
  ∂net_o1/∂w5 = out_h1 = **0.593269992**

∂E_total/∂w5 = 0.741365070 × 0.186815602 × 0.593269992 = **0.082167041**

w5⁺ = w5 − η·∂E/∂w5 = 0.40 − 0.5(0.082167041) = **0.358916480**

### w6, w7, w8 (same process)

δ_o1 = 0.741365070 × 0.186815602 = 0.138498562
δ_o2 = −(0.99 − 0.772928465) × 0.772928465(1 − 0.772928465) = −0.038098236

| Weight | ∂E/∂w | New value |
|---|---|---|
| w6 = δ_o1·out_h2 | 0.082667628 | 0.45 − 0.5(0.082667628) = **0.408666186** |
| w7 = δ_o2·out_h1 | −0.022602540 | 0.50 + 0.5(0.022602540) = **0.511301270** |
| w8 = δ_o2·out_h2 | −0.022740242 | 0.55 + 0.5(0.022740242) = **0.561370121** |
| b2 = δ_o1 + δ_o2 | 0.100400325 | 0.60 − 0.5(0.100400325) = **0.549799837** |

### Hidden layer — w1, w2, w3, w4

∂E_total/∂w1 = ∂E_total/∂out_h1 · ∂out_h1/∂net_h1 · ∂net_h1/∂w1
∂E_total/∂out_h1 = ∂E_o1/∂out_h1 + ∂E_o2/∂out_h1 (using the **original** w5…w8)

- ∂E_o1/∂out_h1 = δ_o1 · w5 = 0.138498562 × 0.40 = 0.055399425
- ∂E_o2/∂out_h1 = δ_o2 · w7 = −0.038098236 × 0.50 = −0.019049119
- ∂E_total/∂out_h1 = **0.036350306**
- ∂out_h1/∂net_h1 = out_h1(1 − out_h1) = **0.241300709**
- ∂net_h1/∂w1 = x1 = **0.05**

∂E_total/∂w1 = 0.036350306 × 0.241300709 × 0.05 = **0.000438568**
w1⁺ = 0.15 − 0.5(0.000438568) = **0.149780716**

For h2: ∂E_total/∂out_h2 = δ_o1·w6 + δ_o2·w8 = 0.041370323, out_h2(1 − out_h2) = 0.240613417

| Weight | ∂E/∂w | New value |
|---|---|---|
| w2 = δ_h1·x2 | 0.000877135 | **0.199561432** |
| w3 = δ_h2·x1 | 0.000497713 | **0.249751144** |
| w4 = δ_h2·x2 | 0.000995425 | **0.299502287** |
| b1 = δ_h1 + δ_h2 | 0.018725609 | **0.340637195** |

---

## Final: updated weights after the first round

| W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | B1 | B2 |
|---|---|---|---|---|---|---|---|---|---|
| 0.149780716 | 0.199561432 | 0.249751144 | 0.299502287 | 0.358916480 | 0.408666186 | 0.511301270 | 0.561370121 | 0.340637195 | 0.549799837 |

When we fed forward 0.05 and 0.1 originally, **the error on the network was 0.298371109**.
After this first round of backpropagation, **the total error is now down to 0.285750887**.

> If the biases are kept fixed (only W1–W8 updated), the error after the first round is 0.291027774.

---

## After 10,000 iterations (Bp.ipynb)

| | Biases updated | Biases fixed |
|---|---|---|
| Total error | 0.0000043553 | 0.0000351019 |
| Prediction o1 (target 0.01) | **0.012102159** | 0.015913620 |
| Prediction o2 (target 0.99) | **0.987928390** | 0.984064274 |

Feeding forward 0.05 and 0.1 now gives **≈ 0.0121 and ≈ 0.9879**, very close to the targets 0.01 and 0.99.
