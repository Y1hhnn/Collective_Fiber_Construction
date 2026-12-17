"""Construct a four-UR5 COMPAS FAB workcell. SI units throughout."""
from pathlib import Path
from math import sin,cos,pi
import tempfile
from xml.etree import ElementTree as ET
import numpy as np
import compas_fab
from compas.geometry import Frame
from compas_fab.backends import UR5Kinematics
import pybullet as pb

URDF=Path(compas_fab.get('universal_robot/ur_description/urdf/ur5.urdf'))
FK=UR5Kinematics()
ANGLE=2*pi/36
SHOULDER=.089159

def goal(d,z,r,b,l,off=0):
    a=d*ANGLE
    return Frame([b-(r+l)*cos(a),-(r+l)*sin(a),r*.2*(z-12)+SHOULDER+off],
                 [cos(a),sin(a),0],[0,0,1])

def file_for(directory,l):
    xml=ET.fromstring(URDF.read_text().replace('package://ur_description',str(URDF.parents[1])))
    for link in xml.findall('link'):
        for v in link.findall('visual'):
            link.remove(v)
    # The published EE is a small dummy box. Replace with a shaft at +X.
    ee=xml.find("link[@name='ee_link']")
    for v in ee.findall('collision'):
        ee.remove(v)
    col=ET.SubElement(ee,'collision')
    ET.SubElement(col,'origin',rpy=f'0 {pi/2} 0',xyz=f'{l/2} 0 0')
    ET.SubElement(ET.SubElement(col,'geometry'),'cylinder',radius='.006',length=str(l))
    for link in xml.findall('link'):
        if link.find('inertial') is None:
            inert=ET.SubElement(link,'inertial')
            ET.SubElement(inert,'mass',value='0')
            ET.SubElement(inert,'inertia',ixx='0',iyy='0',izz='0',ixy='0',ixz='0',iyz='0')
    path=Path(directory)/'ur5_tool.urdf'
    ET.ElementTree(xml).write(str(path))
    return str(path)

class Cell:
    def __init__(self,r,b,l,off=0,n=4):
        self.r,self.b,self.l,self.off=r,b,l,off
        self.client=pb.connect(pb.DIRECT)
        self.bodies=[]
        with tempfile.TemporaryDirectory() as tmp:
            path=file_for(tmp,l)
            for i in range(n):
                a=i*pi/2
                pos=[b*cos(a),b*sin(a),-SHOULDER-off]
                ori=pb.getQuaternionFromEuler([0.,0.,pi+a])
                self.bodies.append(pb.loadURDF(path,pos,ori,useFixedBase=True,flags=pb.URDF_USE_SELF_COLLISION,physicsClientId=self.client))
        shape=pb.createCollisionShape(pb.GEOM_CYLINDER,radius=r,height=4.8*r,physicsClientId=self.client)
        self.shell=pb.createMultiBody(baseCollisionShapeIndex=shape,physicsClientId=self.client)
        rb=self.bodies[0]
        info=[pb.getJointInfo(rb,j,physicsClientId=self.client) for j in range(pb.getNumJoints(rb,physicsClientId=self.client))]
        self.limits=np.array([[j[8],j[9],j[11]] for j in info if j[2]==pb.JOINT_REVOLUTE])
        self.names=[j[1].decode() for j in info if j[2]==pb.JOINT_REVOLUTE]
        assert [j[0] for j in info if j[2]==pb.JOINT_REVOLUTE]==[1,2,3,4,5,6]
        assert info[7][12]==b'ee_link'
    def set(self,i,q):
        body=self.bodies[i]
        for j,a in enumerate(q,1):
            pb.resetJointState(body,j,float(a),physicsClientId=self.client)
    def local(self,i,gap):
        a=self.bodies[i]
        # Ignore adjacent links with intentional common interfaces.
        self_hits=[x for x in pb.getClosestPoints(a,a,gap,physicsClientId=self.client)
                   if x[3]+1<x[4]]
        # EE shaft terminates on mold. Check shaft separately at the contact.
        mold_hits=[x for x in pb.getClosestPoints(a,self.shell,gap,physicsClientId=self.client)
                   if x[3]!=7]
        return self_hits,mold_hits
    def pair(self,i,j,gap):
        return pb.getClosestPoints(self.bodies[i],self.bodies[j],gap,physicsClientId=self.client)
    def close(self):
        pb.disconnect(physicsClientId=self.client)
