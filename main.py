import cv2
import mediapipe as mp
import numpy as np
import time

confidence = float
webcam_image = np.ndarray


class Detector:
    def __init__(self,
                 mode: bool = False,
                 number_hands: int = 2,
                 model_complexity: int = 1,
                 min_detection_confidence: confidence = 0.5,
                 min_tracking_confidence: confidence = 0.5):

        self.mode = mode
        self.max_num_hands = number_hands
        self.model_complexity = model_complexity
        self.detection_confidence = min_detection_confidence
        self.tracking_confidence = min_tracking_confidence


        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_num_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )

        self.mp_draw = mp.solutions.drawing_utils
        self.tip_ids = [4, 8, 12, 16]


    def find_hands(self, img: webcam_image, draw_hands: bool = True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks and draw_hands:
            for hand in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand,
                    self.mp_hands.HAND_CONNECTIONS
                )
        return img


    def find_position(self, hand_number: int = 0):
        if not self.results.multi_hand_landmarks:
            return None

        return self.results.multi_hand_landmarks[hand_number]


if __name__ == "__main__":
    Detec = Detector()

    cap = cv2.VideoCapture(0)

    while True:
        ret, img = cap.read()
        if not ret:
            break

        img = Detec.find_hands(img)

        hand = Detec.find_position()
        print(hand)

        cv2.imshow("Webcam do Thiago", img)

        if cv2.waitKey(20) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
