# Business Report - Customer Segmentation

## 1. Objective
Group customers into distinct segments so marketing, pricing and retention efforts can be targeted instead of one-size-fits-all.

## 2. Data & method
- Customers analysed: **200**
- Features used for clustering: **Age, Annual Income (k$), Spending Score (1-100)** (standardised with z-scores so no feature dominates)
- Number of clusters chosen with the elbow method and silhouette score: silhouette peaked at k = **7**; final model uses **k = 5** (silhouette = **0.42**)
- PCA reduces the features to 2 dimensions for visualisation; the two components explain **86%** of the variance.

## 3. Segments

### Premium Spenders  (41 customers, 20.5%)
- Profile (average): Age: 30.7; Annual Income (k$): 85.5; Spending Score (1-100): 81.8
- **Recommended action:** Top-priority group. Reward loyalty, offer early access to new products and VIP perks.

### Budget-Conscious (older)  (38 customers, 19.0%)
- Profile (average): Age: 44.3; Annual Income (k$): 27.9; Spending Score (1-100): 25.4
- **Recommended action:** Price sensitive. Use discounts and value packs, but avoid heavy marketing spend.

### Enthusiastic Spenders (younger)  (41 customers, 20.5%)
- Profile (average): Age: 24.5; Annual Income (k$): 26.5; Spending Score (1-100): 76.0
- **Recommended action:** Spend beyond their income. Push bundles, instalment plans and loyalty points; watch for churn if prices rise.

### Cautious High-Earners (older)  (39 customers, 19.5%)
- Profile (average): Age: 40.5; Annual Income (k$): 88.3; Spending Score (1-100): 16.7
- **Recommended action:** Big untapped potential. Use targeted promotions, quality/trust messaging and personalised offers to raise spending.

### Average Customers  (41 customers, 20.5%)
- Profile (average): Age: 32.8; Annual Income (k$): 54.9; Spending Score (1-100): 49.7
- **Recommended action:** The stable core. Keep engaged with regular, low-cost campaigns and upsell gradually.

## 4. Key insights
- The highest-spending segment is **Premium Spenders** (20.5% of customers, average Spending Score (1-100) 81.8).
- Income alone does not predict spending: several segments share similar Annual Income (k$) but differ sharply in Spending Score (1-100), which is why behaviour-based segments beat income brackets.
- Prioritise retention for the top spending segment, and growth campaigns for the high-income / low-spend segment.

## 5. Limitations & next steps
- K-Means assumes roughly spherical clusters and is sensitive to scaling and outliers.
- Segments are a snapshot; re-run periodically as customer behaviour changes.
- Next steps: add purchase-frequency and recency features (RFM), test other algorithms (hierarchical, DBSCAN), and A/B test the recommended campaigns.

Plots: `reports/elbow_silhouette.png`, `reports/segments_pca.png`, `reports/income_vs_spending.png`, `reports/segment_sizes.png`.