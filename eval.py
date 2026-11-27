from rag import retrive_ids, retrive, ask_llm, chunks, CHAT_MODEL
import pandas as pd
import sys
from datetime import date
from pathlib import Path

df = pd.read_json('questions.json')

ansable = df[df["chunk_id"].notna()].copy()
unansable = df[df['chunk_id'].isna()]

ansable["chunk_id"] = ansable['chunk_id'].astype(int)

ranks = []
for q, cid in zip(ansable["question"], ansable['chunk_id']):
    ids = retrive_ids(q, k= len(chunks))
    ranks.append(list(ids).index(cid) + 1)

ansable["rank"] = ranks

hit1 = (ansable["rank"] <= 1).mean()
hit3 = (ansable["rank"] <= 3).mean()
mrr = (1 / ansable["rank"]).mean()

print("hit@1:", hit1)
print("hit@3:", hit3)
print("MRR:  ", mrr)

print(ansable[ansable["rank"] > 3][["question", "chunk_id", "rank"]])

def rag_answer(question):
    context = "\n\n".join(retrive(question))
    prompt = f""" Ans the Question using context below.
If ans not in context, say "IDK".
Ans in one short sentence.
Copy numbers exactly from the context.

Context:
{context}

Question: {question}

"""
    return ask_llm(prompt).strip()

def is_idk(ans):
    return "IDK" in ans.upper()

ansable["model_ans"] = [rag_answer(q) for q in ansable["question"]]
unansable = unansable.copy()
unansable["model_ans"] = [rag_answer(q) for q in unansable["question"]]

# Unanswerable Qs should get IDK, answerable Qs should not
idk_unans = unansable["model_ans"].apply(is_idk).mean()
idk_ans = ansable["model_ans"].apply(is_idk).mean()

print("\nIDK on unanswerable:", idk_unans)
print("IDK on answerable:  ", idk_ans)

# Wrong IDKs and made-up answers
print("\nSaid IDK but answer was in handbook:")
print(ansable[ansable["model_ans"].apply(is_idk)][["question", "answer"]])
print("\nAnswered but should have said IDK:")
print(unansable[~unansable["model_ans"].apply(is_idk)][["question", "model_ans"]])

# LLM AS JUDGE
# Ask the LLM if the model answer matches the expected one
def judge(q, exp, got):
    if is_idk(got): # IDK on an answerable Q is always wrong, no need to ask the LLM
        return False
    prompt = f"""Question: {q}
Expected answer: {exp}
Model answer: {got}

Look at the model's final answer. Is it the same as the expected answer?
- Every number must match the expected answer digit by digit.
- If the model adds a condition or exception that changes the meaning, it is wrong.
- Different wording, extra details, or leaving out small details are fine if the main fact is right.
Reply only YES or NO."""
    return ask_llm(prompt).strip().upper().startswith("YES")

ansable["correct"] = [judge(q, e, g) for q, e, g in zip(ansable["question"], ansable["answer"], ansable["model_ans"])]

total = ansable["correct"].sum() + unansable["model_ans"].apply(is_idk).sum()
print("\nCorrect on answerable:", ansable["correct"].mean())
print("Overall correct:      ", total / len(df))

print("\nJudge says wrong:")
print(ansable[~ansable["correct"]][["question", "answer", "model_ans"]].to_string())

# Compare the rest by eye
print("\nExpected vs model:")
for q, exp, got, ok in zip(ansable["question"], ansable["answer"], ansable["model_ans"], ansable["correct"]):
    print(f"\nQ:        {q}\nExpected: {exp}\nModel:    {got}\nJudge:    {'OK' if ok else 'WRONG'}")

# SAVING RESULTS
# Every run adds 1 row to results.csv, so we can see how the scores change over time
# Run with a note about what changed: uv run eval.py "shorter prompt"
note = sys.argv[1] if len(sys.argv) > 1 else ""
row = pd.DataFrame([{
    "date": date.today(),
    "note": note,
    "chat_model": CHAT_MODEL,
    "hit@1": round(hit1, 3),
    "hit@3": round(hit3, 3),
    "MRR": round(mrr, 3),
    "idk_unanswerable": round(idk_unans, 3),
    "idk_answerable": round(idk_ans, 3),
    "correct_answerable": round(ansable["correct"].mean(), 3),
    "overall_correct": round(total / len(df), 3),
}])
row.to_csv("results.csv", mode="a", header=not Path("results.csv").exists(), index=False)
print("\nSaved to results.csv")
