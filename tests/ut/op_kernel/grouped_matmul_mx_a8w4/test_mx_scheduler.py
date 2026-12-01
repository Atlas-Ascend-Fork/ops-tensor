# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software under the CANN Open Software License Agreement Version 2.0.
"""Compile the actual scheduler against a coordinate/shape reference, without NPU hardware."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]


class SchedulerTest(unittest.TestCase):
    def test_block_coverage_order_and_empty_experts(self):
        compiler = os.environ.get("MX_POLICY_CXX")
        if not compiler:
            self.skipTest("Set MX_POLICY_CXX to a host C++17 compiler")
        header = ROOT / "include/blaze/gemm/block/block_scheduler_wqgmm_n_resplit.h"
        source = re.sub(
            r"^#(?:include|pragma)[^\n]*",
            "",
            header.read_text(encoding="utf-8"),
            flags=re.M,
        )
        prefix = r"""
#include <cassert>
#include <cstdint>
#include <tuple>
#include <vector>
#include <algorithm>
#define __aicore__
#define ASCEND_IS_AIV (AscendC::vectorLane)
namespace AscendC {
namespace Std = std;
uint64_t coreIndex; bool vectorLane;
uint64_t GetBlockIdx(){ return coreIndex; }
}
namespace asc { namespace te {
template<class... T> using shape = std::tuple<T...>;
template<class... T> using coord = std::tuple<T...>;
template<size_t I, class T> auto get(const T& value){return std::get<I>(value);}
} }
namespace Blaze { namespace Gemm {
constexpr uint32_t MNK_M=0, MNK_N=1;
template<class A,class B> auto CeilDiv(A a,B b){return (a+b-1)/b;}
} }
"""
        suffix = r"""
using Shape = asc::te::shape<int64_t,int64_t,int64_t>;
template<bool ColumnFirst,bool Incremental> void check(){
 using Scheduler=Blaze::Gemm::Block::BlockSchedulerWqgmmNResplit<Shape,ColumnFirst,Incremental>;
 for(uint64_t cores: {1UL,2UL,8UL,32UL,64UL}){
  for(uint64_t baseM: {64UL,128UL,256UL}){
   for(bool aiv: {false,true}){
    for(uint64_t core=0;core<cores;++core){
     AscendC::vectorLane=aiv;AscendC::coreIndex=aiv?core*2:core;
     typename Scheduler::Params params{3,256,2,128,1,64,cores,6,int32_t(baseM),1085};
     Scheduler scheduler(params);uint64_t start=0,previous=0;
     for(int64_t m: {0L,1L,63L,64L,127L,128L,144L,256L,0L,257L,511L,8193L}){
      start=(start+previous)%cores;
      uint64_t mBlocks=(m+baseM-1)/baseM;
      uint64_t mStep=mBlocks?(m+mBlocks-1)/mBlocks:0;
      uint64_t total=mBlocks*6;previous=total;
      scheduler.UpdateNextProblem(Shape{m,0,0});
      uint64_t index=(core+cores-start)%cores;
      typename Scheduler::BlockCoord coord{};typename Scheduler::BlockShape shape{};
      while(scheduler.GetTileIdx(coord,shape)){
       assert(index<total);
       uint64_t mi=ColumnFirst?index%mBlocks:index/6;
       uint64_t ni=ColumnFirst?index/mBlocks:index%6;
       uint64_t mo=mi*mStep;
       uint64_t no=ni<3?ni*256:ni<5?768+(ni-3)*128:1024;
       uint64_t width=ni<3?256:ni<5?128:64;
       auto expected=typename Scheduler::BlockShape{int64_t(std::min(mStep,uint64_t(m)-mo)),int64_t(std::min(width,1085-no)),0,0};
       assert(std::get<0>(coord)==int64_t(mo)&&std::get<1>(coord)==int64_t(no));
       assert(shape==expected&&scheduler.GetBlockShape(coord)==expected);
       index+=cores;
      }
      assert(index>=total);
     }
    }
   }
  }
 }
}
int main(){check<false,false>();check<false,true>();check<true,false>();check<true,true>();}
"""
        args = [compiler] + (["c++"] if Path(compiler).stem == "zig" else [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.cpp"
            binary = Path(directory) / "scheduler.exe"
            path.write_text(prefix + source + suffix, encoding="utf-8")
            result = subprocess.run(
                args + ["-std=c++17", str(path), "-o", str(binary)],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            subprocess.run([str(binary)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
