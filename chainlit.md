# Welcome to the Grounded RAG Chatbot

Upload **PDF**, **TXT**, or **Markdown** files using the **Upload documents** button, the paperclip icon, or `/upload`.

- **Strict document-only answers**: Once documents are uploaded (or `RAG_ENABLED=true`), answers are generated **only** from your uploaded files with source citations (`[1]`, `[2]`).
- **No hallucinations**: If the relevant information is not present in your uploaded documents, the chatbot replies: `No info found in the uploaded documents.`
- **Flexible backends**: Works out of the box with local BM25 (no extra API needed) or semantic embeddings when `EMBEDDING_MODEL` is set in `.env`.
