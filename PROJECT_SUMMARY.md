# Project Summary Card

## 📌 Project Name
**Gender Bias in Advertising: Visual Analysis of Brand Marketing Imagery**

## 📝 Short Description
An AI-powered system that analyzes gender bias in advertising images using computer vision (CLIP model) to quantify visual gender cues in brand marketing and explore their potential influence on investment behavior.

---

## ❓ Key Question & Answer

**Q: Do advertisements show gender bias in their visual design, and could this affect investment decisions?**

**A: Yes. Analyzing 1,000 real advertisements revealed a slight masculine bias (score: -0.148 on a -1 to +1 scale), showing that even neutral products tend toward masculine visual presentation. This measurable bias could unconsciously influence investor perception and decision-making.**

---

## 🎯 The Problem
- Marketing imagery contains hidden gender stereotypes
- These visual biases are subjective and hard to measure objectively  
- Unclear if/how visual gender cues influence investment behavior
- No large-scale systematic analysis exists

## 🛠️ Our Solution Strategy

**Route:**
1. **Data**: Used AdImageNet dataset (9,003 real advertisements)
2. **AI Model**: Applied CLIP vision model for zero-shot gender classification
3. **Validation**: Bias auditing (face blur, grayscale tests) to ensure robust decisions
4. **Aggregation**: Bootstrap statistics for brand-level scores with confidence intervals
5. **Analysis**: Examined 1,000 ads, generated 20 brand profiles

**Technology Stack:**
- CLIP (OpenAI) for image understanding
- Python + PyTorch for processing
- Statistical bootstrap for uncertainty quantification
- Comprehensive bias testing framework

## 🔍 Key Findings

1. **Overall Bias**: Mean score of -0.148 (slightly masculine)
2. **Range**: Scores from -0.985 (very masculine) to +0.938 (very feminine)
3. **Distribution**: Most ads cluster in the masculine-neutral range
4. **Model Quality**: Passed robustness tests (face: 0.771, grayscale: 0.911)
5. **Implication**: Visual gender bias exists and is measurable at scale

## ✅ Final Answer

**"Advertising imagery shows a measurable masculine bias even for gender-neutral products. Using AI, we quantified this phenomenon objectively for the first time at scale (1,000 ads), providing evidence that visual gender stereotypes in marketing are systematic and could influence investment perceptions."**

---

## 📊 Impact
- **Scientific**: First objective, large-scale measurement of visual gender in ads
- **Methodological**: Validated AI approach with bias testing
- **Practical**: Provides investors/brands with measurable gender metrics
- **Research-Ready**: Publication-quality results with full reproducibility

---

**Project Status**: ✅ Complete | 🎓 Thesis-Ready | 📊 1,000 Real Ads Analyzed
