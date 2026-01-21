# HuggingFace Authentication Guide for AdImageNet

## 🔐 How to Give Access to the Real Dataset

The AdImageNet dataset is **gated** on HuggingFace. Here are your options:

---

## Step 1: Request Dataset Access (REQUIRED FIRST)

1. Visit: https://huggingface.co/datasets/PeterBrendan/AdImageNet
2. Click "Request Access" or accept the dataset terms
3. Wait for approval (may be instant or take hours/days depending on dataset owner)

**You must complete this step before any authentication method will work!**

---

## Step 2: Choose Authentication Method

### **Option 1: Provide Your HuggingFace Token** (Easiest)

1. Go to https://huggingface.co/settings/tokens
2. Click "+ Create new token"
3. Name it (e.g., "AdImageNet Access")
4. Select **"Read"** permission
5. Click "Generate token"
6. Copy the token (starts with `hf_...`)
7. **Paste it in chat** (I'll use it to authenticate)

**Security Note**: The token is only for read access and can be revoked anytime.

---

### **Option 2: Manual Login via Terminal**

Run these commands in your terminal:

```bash
cd "Image Analysis Gender Biases Stock Investments"
source venv/bin/activate
huggingface-cli login
```

When prompted, paste your token. It will be saved to `~/.cache/huggingface/token`

Then tell me "authentication complete" and I'll run the project!

---

### **Option 3: Environment Variable**

Add to your shell profile or run temporarily:

```bash
export HF_TOKEN="hf_your_token_here"
```

Then tell me to proceed and I'll use this token.

---

## What Happens After Authentication?

Once authenticated, I will:

1. ✅ Load the **real AdImageNet dataset** (instead of mock data)
2. ✅ Process **thousands of real advertising images**
3. ✅ Extract actual **brand metadata**
4. ✅ Generate **meaningful gender bias scores**
5. ✅ Create **publication-quality results** for your thesis

---

## Current Status

- ✅ HuggingFace CLI installed in your virtual environment
- ✅ All code ready to use AdImageNet (configured in `src/config.py`)
- ⏳ **Waiting for your authentication**

---

## Quick Decision Guide

**Have a HuggingFace account?**
- Yes → Use Option 1 (easiest, share token with me)
- No → Create account first at https://huggingface.co/join

**Prefer I don't see your token?**
- Use Option 2 (login yourself, then tell me to run)

**Want automated scripts to work?**
- Use Option 3 (environment variable)

---

**Choose an option and I'll proceed immediately!** 🚀
