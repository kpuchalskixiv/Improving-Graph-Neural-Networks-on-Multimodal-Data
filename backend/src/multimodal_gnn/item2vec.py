import os
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from gensim.models import Word2Vec


class Item2Vec:
    def __init__(
        self,
        vector_size=200,
        alpha=0.035,
        epochs=20,
        window=15,
        workers=-1,
        rng: np.random.Generator | None = None,
    ):
        if workers < 0:
            workers = os.cpu_count() or 1
        self.rng = rng or np.random.default_rng()

        self.model = Word2Vec(
            vector_size=vector_size,
            alpha=alpha,
            epochs=epochs,
            window=window,
            workers=workers,
            min_count=0,
        )

        self.grouped_pdf: pd.Series | None = None

    def train(
        self,
        train_pdf,
        user_col="reviewerID",
        item_col="asin",
        permutations=True,
        corpus_file=None,
        update=False,
        epochs=None,
    ):
        if epochs is None:
            epochs = self.model.epochs

        grouped_pdf = train_pdf.groupby(user_col)[item_col].apply(lambda xs: list(map(str, xs)))
        self.grouped_pdf = grouped_pdf

        with NamedTemporaryFile("w+") as temp_file:
            if corpus_file is None:
                for items in grouped_pdf.values:
                    if permutations:
                        for _ in range(int(np.sqrt(len(items)))):
                            temp_file.write(" ".join(self.rng.permutation(items)) + "\n")
                    else:
                        temp_file.write(" ".join(items) + "\n")
                temp_file.flush()
                corpus_file = temp_file.name

            self.model.build_vocab(corpus_file=corpus_file, update=update)
            self.model.train(
                corpus_file=corpus_file,
                total_examples=self.model.corpus_count,
                epochs=epochs,
                total_words=self.model.corpus_total_words,
            )

    def calculate_user_embedding(self, items):
        items = list(map(self.model.wv.get_index, items))

        l1 = np.sum(self.model.wv.vectors[np.asarray(items)], axis=0)
        if self.model.cbow_mean:
            l1 /= len(items)

        return l1

    def generate_item_embeddings(self):
        embeddings_pdf = pd.DataFrame(self.model.wv.vectors, index=np.array(self.model.wv.index_to_key, dtype=int))
        embeddings_pdf.columns = pd.Index([str(column) for column in embeddings_pdf.columns])
        return embeddings_pdf.copy()

    def generate_user_embeddings(self):
        if self.grouped_pdf is None:
            raise RuntimeError("Item2Vec must be trained before generating user embeddings")
        embeddings = []
        for items in self.grouped_pdf.values:
            embeddings.append(self.calculate_user_embedding(items))

        embeddings_pdf = pd.DataFrame(embeddings, index=self.grouped_pdf.index)
        embeddings_pdf.columns = pd.Index([str(column) for column in embeddings_pdf.columns])
        return embeddings_pdf.copy()
