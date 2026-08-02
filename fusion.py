class Fusion:

    @staticmethod
    def accept(text, prob, min_prob=0.55, min_len=1):

        text = (text or "").strip()

        if not text:
            return False

        if len(text) < min_len:
            return False

        if prob is not None and prob < min_prob:
            return False

        return True