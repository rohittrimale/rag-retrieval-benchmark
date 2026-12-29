I tried the same three vectors in NumPy, FAISS and USearch. All three agreed on the nearest match. One line of filtering threw it away.

My query was [1, 0]. The identical vector scored 1 in cosine similarity and 0 in cosine distance. Applying raw >= 0.70 to the distance kept only the perpendicular vector.

I built a small Python retrieval lab to see what that meant for text. On six questions and 18 labeled passages, using normalized word counts and exact USearch retrieval, I measured recall@3 of

• 16.7% with raw distance >= 0.70
• 33.3% with 1 − distance >= 0.70
• 66.7% without a cutoff

Converting the distance aligned the results with FAISS and NumPy. The cutoff still removed half the relevant passages found in the top three.

My takeaway from this small experiment is to test score direction with a known match first, then tune the cutoff on representative questions.

#AIEngineering #RAG #InformationRetrieval
