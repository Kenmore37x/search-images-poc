# Search Images using Embeddings

This is a PoC for image search tool.

## Features

1. Backend API:	The API supports uploading or querying images.
2. Embedding Model:	When an image is uploaded, the image is converted to an embedding using **FAISS**.
3. Vector Database:	The embeddings are stored in a vector database which supports similarity search. 
4. Search: The similarity search can be performed with an image or a text. The top-k similar images are returned with similarity scores.  
5. Storage:	actual image files are stored locally.

