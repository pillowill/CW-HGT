from extended_train import run,setup,tr,seeds,ProcessPoolExecutor
jobs=[('ARNRandomNeg',s,f'cv/{i:02}') for i in range(1,11) for s in seeds]

def variant(arm,seed,split):
    assert arm=='ARNRandomNeg'
    return (*setup('ARN',seed,split),'A0',tr.loss)

def train(job):run(job,variant)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(train,jobs))
