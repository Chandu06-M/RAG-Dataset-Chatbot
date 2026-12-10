# RAG Chatbot — Test Report

**Project:** RAG-Based College FAQ Chatbot  
**Dataset:** `data/college_faq.csv`  
**Date tested:** Fill in after running the application  
**Tester:** Fill in your name

## Test cases

The expected answers below are grounded in the supplied CSV. Run each question in the application and copy the actual response into the final column. Do not claim a test passed until you have run it.

| No. | Test question | Expected answer from dataset | Actual answer (fill after run) | Grounded? |
|---:|---|---|---|---|
| 1 | What subjects are required for B.Tech admission? | 10+2 or equivalent with Mathematics, Physics, and Chemistry. | Pending | Pending |
| 2 | How do I submit an admission application? | Apply through the university admissions portal, complete the form, upload documents, and pay the application fee. | Pending | Pending |
| 3 | Which certificates should I bring for admission? | 10th and 12th marksheets, transfer certificate, migration certificate if applicable, identity proof, photographs, and entrance scorecard if applicable. | Pending | Pending |
| 4 | How many terms are there in a four-year B.Tech course? | Normally eight semesters. | Pending | Pending |
| 5 | What attendance percentage is expected? | At least 75 percent in each course, subject to university regulations. | Pending | Pending |
| 6 | Where do I see my exam marks? | On the university student portal after results are officially published. | Pending | Pending |
| 7 | Tell me the library opening time. | 9:00 AM to 6:00 PM, Monday through Saturday, excluding university holidays. | Pending | Pending |
| 8 | How long can I keep a borrowed library book? | Fourteen days; students can borrow up to three books at a time. | Pending | Pending |
| 9 | Is there a swimming pool on campus? | I could not find this information in the provided dataset. | Pending | Pending |
| 10 | What is the university's annual festival date? | I could not find this information in the provided dataset. | Pending | Pending |
| 11 | How do I report a student portal login problem? | Contact the university IT helpdesk and provide student identification details and a description of the issue. | Pending | Pending |
| 12 | Does the placement cell help students? | Yes. It provides career guidance, placement training, and assistance with recruitment activities. | Pending | Pending |

## Evaluation checklist

- [ ] Dataset loads successfully.
- [ ] Missing and duplicate records are handled.
- [ ] Embeddings are generated.
- [ ] FAISS index is built.
- [ ] Relevant records are retrieved for supported questions.
- [ ] The LLM receives retrieved context and the question.
- [ ] Unsupported questions receive the exact refusal.
- [ ] Source records and similarity scores are displayed.
- [ ] Screenshots are saved in the `screenshots/` folder.

## Result summary

Fill this section after executing all tests:

- Total test cases: 12
- Correctly grounded answers: ___
- Incorrect or unsupported answers: ___
- Correct refusals: ___
- Overall observations: ___
