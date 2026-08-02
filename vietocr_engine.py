from PIL import Image

from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg


class VietOCREngine:

    def __init__(self):

        config = Cfg.load_config_from_name("vgg_transformer")
        if not config.get("weights"):
            config["weights"] = "https://vocr.vn/data/vietocr/vgg_transformer.pth"
        config["device"] = "cpu"
        config["predictor"]["beamsearch"] = False

        self.detector = Predictor(config)

    def recognize(self, image):

        if image is None or image.size == 0:
            return "", 0.0
        pil_image = Image.fromarray(image)

        text, prob = self.detector.predict(pil_image, return_prob=True)

        return text.strip(), float(prob)