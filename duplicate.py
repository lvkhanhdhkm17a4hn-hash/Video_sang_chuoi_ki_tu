class DuplicateRemover:

    def __init__(self):
        self._seen = set()
        self._result = []

    def add(self, text):

        text = (text or "").strip()

        if not text:
            return

        key = text.lower()

        if key in self._seen:
            return

        self._seen.add(key)
        self._result.append(text)

    def get_result(self):
        return self._result