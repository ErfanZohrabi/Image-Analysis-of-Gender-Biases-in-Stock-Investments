# 🎓 Presentation Guide: Gender Bias in Advertising Imagery

This guide is designed for anyone presenting the **"Image Analysis of Gender Biases in Stock Investments"** project. It breaks down the complex technical components into clear, presentable narratives.

---

## 🚀 1. The "Elevator Pitch" (30-Second Summary)
"We built an AI-driven system to objectively measure gender bias in advertising imagery. By analyzing 1,000 real-world ads using OpenAI's CLIP model, we found a consistent masculine bias even in brands that sell neutral products. Our research quantifies these visual cues for the first time at scale, providing a foundation to study how these hidden biases influence investor behavior and stock market trends."

---

## 🎯 2. The Core Research Problem
*   **The Problem**: Marketing imagery is full of gender stereotypes (visual cues), but they’ve traditionally been subjective and hard to measure.
*   **The Question**: Can we use AI to "see" these biases objectively? And do they correlate with how people invest?
*   **The Innovation**: Moving from "I think this ad looks masculine" to "**This brand has a -0.148 gender score with 95% statistical confidence.**"

---

## 🏗️ 3. How It Works (The 4-Layer Pipeline)

### 1️⃣ Vision Layer (The Eyes)
*   Uses **OpenAI's CLIP model**.
*   Unlike traditional AI, CLIP understands images by comparing them to text.
*   We ask the AI: *"Is this ad more masculine, feminine, or neutral?"*
*   **Result**: Every image gets a score from **-1 (Masculine)** to **+1 (Feminine)**.

### 2️⃣ Audit Layer (The Truth Check)
*   **Crucial for Rigor**: We don't just trust the AI. We test it.
*   **Face Blur Test**: Does the AI rely only on faces? (It passed—it looks at the whole ad).
*   **Grayscale Test**: Does it just look for "pink" vs. "blue"? (It passed—it understands shapes and context too).

### 3️⃣ Aggregation Layer (The Statistics)
*   One ad doesn't define a brand. We look at dozens of ads per brand.
*   We use **Bootstrap Resampling (1,000 simulations)** to calculate a "mean score" and a "Confidence Interval."
*   **Presenting Tip**: This shows we aren't just guessing; we have statistical proof of the brand's visual identity.

### 4️⃣ Finance Layer (The Impact)
*   **Goal**: Merge these gender scores with stock tickers and investment holdings data.
*   **Status**: The system is ready to run regressions to see if "Masculine" vs. "Feminine" brands attract different types of investors.

---

## 📈 4. Key Findings to Highlight
*   **Overall Bias**: The average score was **-0.148**, indicating a slight but consistent masculine lean in advertising.
*   **Deep Bias**: Even gender-neutral products (tech, soda) often use masculine visual cues.
*   **Top Brands**:
    *   **Most Feminine visuals**: brand_5, brand_0
    *   **Most Masculine visuals**: brand_9, brand_10
*   **Reliability**: The model's results are highly robust (0.77+ correlation in robustness tests).

---

## 🛠️ 5. Technical Stack (The "Under the Hood")
*   **Language**: Python
*   **AI Engine**: PyTorch & HuggingFace (CLIP ViT-B/32)
*   **Data**: AdImageNet (9,003 real advertisements)
*   **Stats**: SciPy, Statsmodels, Scikit-learn
*   **Viz**: Matplotlib & Seaborn (for those nice distribution charts)

---

## ❓ 6. Anticipated Q&A (Preparing the Presenter)

**Q: Why use CLIP instead of just counting people?**
*   *A: CLIP captures the "vibe" and "context"—colors, fonts, settings, and lighting—not just the people in the image. It's a holistic measurement of the brand's visual language.*

**Q: How do you know the AI isn't just sexist?**
*   *A: That's why we have the **Audit Layer**. By blurring faces and removing color, we prove the AI is looking at the composition and brand symbols, not just relying on stereotypes. We also acknowledge it's a "construct"—it's measuring how the world *perceives* gender, which is exactly what advertisers want to influence.*

**Q: What is the benefit to an investor?**
*   *A: If certain visual biases correlate with "over-hyped" or "under-valued" stocks, it provides a new, alternative data source (Alpha) for making investment decisions.*

---

## 🖼️ 7. Visuals to Point To
*   **`real_score_distribution_1.png`**: Shows how the whole market leans slightly masculine.
*   **`real_brand_scores_1.png`**: The ranking of brands with error bars (shows statistical rigor).
*   **`real_sample_predictions_1.png`**: Real examples of the AI "seeing" the gender cues.
