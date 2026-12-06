set -e
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext/orbslam3
python3 - <<'PY'
import re
s=open('src/System.cc').read()
s=s.replace('void System::SaveTrajectoryTUM(const string &filename)','''void System::DumpAllFramesC0(const string &filename)
{
    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    ofstream f; f.open(filename.c_str()); f << fixed;
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();
    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        if(*lbL) continue;
        KeyFrame* pKF = *lRit;
        Sophus::SE3f Trw;
        while(pKF->isBad()) { Trw = Trw * pKF->mTcp; pKF = pKF->GetParent(); }
        Trw = Trw * pKF->GetPose();
        Sophus::SE3f Twc = ((*lit) * Trw).inverse();
        Eigen::Vector3f twc = Twc.translation(); Eigen::Quaternionf q = Twc.unit_quaternion();
        f << setprecision(6) << *lT << " " << setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << " " << pKF->GetMap()->GetId() << endl;
    }
    f.close();
}

void System::SaveTrajectoryTUM(const string &filename)''',1)
open('src/System.cc','w').write(s)
h=open('include/System.h').read()
h=h.replace('void SaveTrajectoryTUM(const string &filename);','void SaveTrajectoryTUM(const string &filename);\n    void DumpAllFramesC0(const string &filename);',1)
h=re.sub(r'\n(\s*)private:',r'\n\1public:',h)
open('include/System.h','w').write(h)
l=open('src/LoopClosing.cc').read()
l=l.replace('''        if(CheckNewKeyFrames())
        {
            if(mpLastCurrentKF)''','''        if(getenv("C0_NOLOOP") && CheckNewKeyFrames())
        {
            unique_lock<mutex> lk(mMutexLoopQueue); mlpLoopKeyFrameQueue.clear();
        }
        else if(CheckNewKeyFrames())
        {
            if(mpLastCurrentKF)''',1)
open('src/LoopClosing.cc','w').write(l)
PY
grep -n "DumpAllFramesC0" include/System.h | head -2; grep -n "C0_NOLOOP" src/LoopClosing.cc
