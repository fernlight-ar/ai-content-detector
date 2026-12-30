import math
from collections import Counter


class CharacterTfidfVectorizer:

    def __init__(
        self,
        ngram_range=(2, 5),
        max_features=30000,
        min_df=2
    ):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df

        self.vocabulary = {}
        self.idf_values = {}
        self.is_fitted = False

    # Generate character n-grams
    def generate_ngrams(self, text):

        text = (
            text.replace("\r\n", "\n")
                .replace("\r", "\n")
        )

        min_n, max_n = self.ngram_range

        for n in range(min_n, max_n + 1):

            for index in range(len(text) - n + 1):

                yield text[index:index + n]

    # Learn vocabulary and IDF values
    def fit(self, documents):

        document_frequency = Counter()
        total_documents = 0

        for document in documents:

            if not isinstance(document, str):
                raise TypeError("Each document must be a string.")

            total_documents += 1

            unique_ngrams = set(
                self.generate_ngrams(document.lower())
            )

            document_frequency.update(unique_ngrams)

        if total_documents == 0:
            raise ValueError("Cannot fit on an empty dataset.")

        valid_features = [
            (gram, frequency)
            for gram, frequency in document_frequency.items()
            if frequency >= self.min_df
        ]

        valid_features.sort(
            key=lambda item: item[1],
            reverse=True
        )

        selected_features = valid_features[:self.max_features]

        self.vocabulary = {
            gram: index
            for index, (gram, _) in enumerate(selected_features)
        }

        self.idf_values = {}

        for gram, index in self.vocabulary.items():

            frequency = document_frequency[gram]

            self.idf_values[index] = (
                math.log(
                    (1 + total_documents) / (1 + frequency)
                ) + 1
            )

        self.is_fitted = True

        return self

    # Convert code into numerical TF-IDF features
    def transform(self, documents):

        if not self.is_fitted:
            raise ValueError(
                "Vectorizer must be fitted before transformation."
            )

        feature_vectors = []

        for document in documents:

            if not isinstance(document, str):
                raise TypeError("Each document must be a string.")

            counts = Counter(
                self.generate_ngrams(document.lower())
            )

            vector = {}

            for gram, frequency in counts.items():

                if gram not in self.vocabulary:
                    continue

                index = self.vocabulary[gram]

                tf = 1 + math.log(frequency)

                vector[index] = (
                    tf * self.idf_values[index]
                )

            # L2 normalization
            magnitude = math.sqrt(
                sum(value ** 2 for value in vector.values())
            )

            if magnitude > 0:

                vector = {
                    index: value / magnitude
                    for index, value in vector.items()
                }

            feature_vectors.append(vector)

        return feature_vectors

    # Fit and transform together
    def fit_transform(self, documents):

        self.fit(documents)

        return self.transform(documents)


# Test the feature extraction system
if __name__ == "__main__":

    sample_code = [
        """
        def calculate_sum(a, b):
            return a + b
        """,

        """
        def calculate_average(total, count):
            return total / count
        """
    ]

    vectorizer = CharacterTfidfVectorizer(
        ngram_range=(2, 5),
        max_features=500,
        min_df=1
    )

    features = vectorizer.fit_transform(sample_code)

    print("\n========== FEATURE EXTRACTION REPORT ==========")

    print("Total Code Samples:", len(sample_code))

    print("Total Extracted Features:", len(vectorizer.vocabulary))

    for index, vector in enumerate(features):

        print(f"\nCode Sample {index + 1}")
        print("Non-zero Features:", len(vector))

        print("Feature Preview:")
        print(list(vector.items())[:5])

    print("\nFEATURE EXTRACTION COMPLETED!")