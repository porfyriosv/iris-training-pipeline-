from train import train 
def test_train_accuracy(): 
    acc = train() 
    assert acc > 0.8 