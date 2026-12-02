(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.HTDemucs.Matrix;
{$i PasLLM.inc}

interface

uses PasLLM.Types;

// Multiply two FP32 row-major views with arbitrary row pitch and optional transpose.
procedure HTDemucsMultiply(const aRows,aCols,aInner:TPasLLMSizeInt;const aLeft:PPasLLMFloat;const aLeftStride:TPasLLMSizeInt;
                          const aRight:PPasLLMFloat;const aRightStride:TPasLLMSizeInt;const aOutput:PPasLLMFloat;
                          const aOutputStride:TPasLLMSizeInt;const aTransposeLeft,aTransposeRight:boolean);

implementation

uses Math{$ifdef cpuamd64},PasLLM.Tensor{$endif};

// Matrix panel dimensions used by the multiplication kernels.
const PanelRows=4;
      PanelColumns=8;
      DepthBlock=256;

type TPasLLMDemucsProduct=array[0..PanelRows-1,0..PanelColumns-1] of TPasLLMFloat;
     PPasLLMDemucsProduct=^TPasLLMDemucsProduct;
     TPasLLMDemucsKernel=procedure(const aLeft,aRight:PPasLLMFloatArray;const aProduct:PPasLLMDemucsProduct;
                                  const aDepth:TPasLLMSizeInt); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}

// Each step accumulates the outer product of four left and eight right coefficients.
procedure ScalarKernel(const aLeft,aRight:PPasLLMFloatArray;const aProduct:PPasLLMDemucsProduct;
                       const aDepth:TPasLLMSizeInt); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
var Inner,Row,Column:TPasLLMSizeInt;
    Value:TPasLLMFloat;
begin

 FillChar(aProduct^,SizeOf(aProduct^),0);

 for Inner:=0 to aDepth-1 do begin
  for Row:=0 to PanelRows-1 do begin
   Value:=aLeft^[(Inner*PanelRows)+Row];

   for Column:=0 to PanelColumns-1 do begin
    aProduct^[Row,Column]:=aProduct^[Row,Column]+(Value*aRight^[(Inner*PanelColumns)+Column]);
   end;
  end;
 end;

end;

{$ifdef cpuamd64}
procedure AVX2Kernel(const aLeft,aRight:PPasLLMFloatArray;const aProduct:PPasLLMDemucsProduct;
                     const aDepth:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1
 vxorps ymm2,ymm2,ymm2
 vxorps ymm3,ymm3,ymm3
@Inner:
 vmovups ymm4,[rdx]
 vbroadcastss ymm5,dword ptr [rcx]
 vfmadd231ps ymm0,ymm5,ymm4
 vbroadcastss ymm5,dword ptr [rcx+4]
 vfmadd231ps ymm1,ymm5,ymm4
 vbroadcastss ymm5,dword ptr [rcx+8]
 vfmadd231ps ymm2,ymm5,ymm4
 vbroadcastss ymm5,dword ptr [rcx+12]
 vfmadd231ps ymm3,ymm5,ymm4
 add rcx,16
 add rdx,32
 dec r9
 jnz @Inner
 vmovups [r8],ymm0
 vmovups [r8+32],ymm1
 vmovups [r8+64],ymm2
 vmovups [r8+96],ymm3
 vzeroupper
end;
{$endif}

{$if defined(fpc) and defined(cpuaarch64)}
procedure NEONKernel(const aLeft,aRight:PPasLLMFloatArray;const aProduct:PPasLLMDemucsProduct;
                     const aDepth:TPasLLMSizeInt); stdcall; assembler; nostackframe;
asm
 movi v16.4s,#0
 movi v17.4s,#0
 movi v18.4s,#0
 movi v19.4s,#0
 movi v20.4s,#0
 movi v21.4s,#0
 movi v22.4s,#0
 movi v23.4s,#0
.LInner:
 ld4r {v3.4s,v4.4s,v5.4s,v6.4s},[x0],#16
 ld1 {v1.4s,v2.4s},[x1],#32
 fmla v16.4s,v1.4s,v3.4s
 fmla v17.4s,v2.4s,v3.4s
 fmla v18.4s,v1.4s,v4.4s
 fmla v19.4s,v2.4s,v4.4s
 fmla v20.4s,v1.4s,v5.4s
 fmla v21.4s,v2.4s,v5.4s
 fmla v22.4s,v1.4s,v6.4s
 fmla v23.4s,v2.4s,v6.4s
 subs x3,x3,#1
 b.ne .LInner
 st1 {v16.4s,v17.4s,v18.4s,v19.4s},[x2],#64
 st1 {v20.4s,v21.4s,v22.4s,v23.4s},[x2]
end;
{$ifend}

// Pack partial panels with zero lanes so a single inner kernel also covers the edges.
procedure Pack(const aSource:PPasLLMFloatArray;const aStride,aSize,aDepthStart,aDepth,aWidth:TPasLLMSizeInt;
               const aContiguous:boolean;var aPacked:TPasLLMFloatDynamicArray);
var Panel,Lanes,Inner,Lane,Position,Source:TPasLLMSizeInt;
begin

 Panel:=0;
 Position:=0;

 while Panel<aSize do begin

  Lanes:=min(aWidth,aSize-Panel);

  for Inner:=aDepthStart to (aDepthStart+aDepth)-1 do begin

   if aContiguous then begin
    Source:=(Inner*aStride)+Panel;
    Move(aSource^[Source],aPacked[Position],Lanes*SizeOf(TPasLLMFloat));
   end else begin

    Source:=(Panel*aStride)+Inner;

    for Lane:=0 to Lanes-1 do begin
     aPacked[Position+Lane]:=aSource^[Source];
     inc(Source,aStride);
    end;

   end;

   if Lanes<aWidth then begin
    FillChar(aPacked[Position+Lanes],(aWidth-Lanes)*SizeOf(TPasLLMFloat),0);
   end;

   inc(Position,aWidth);

  end;

  inc(Panel,aWidth);

 end;

end;

// Multiply the input matrices with the kernel available on this CPU.
procedure HTDemucsMultiply(const aRows,aCols,aInner:TPasLLMSizeInt;const aLeft:PPasLLMFloat;const aLeftStride:TPasLLMSizeInt;
                          const aRight:PPasLLMFloat;const aRightStride:TPasLLMSizeInt;const aOutput:PPasLLMFloat;
                          const aOutputStride:TPasLLMSizeInt;const aTransposeLeft,aTransposeRight:boolean);
var Left,Right:TPasLLMFloatDynamicArray;
    Product:TPasLLMDemucsProduct;
    Kernel:TPasLLMDemucsKernel;
    DepthStart,Depth,Row,Column,LocalRow,LocalColumn,Rows,Columns,Position:TPasLLMSizeInt;
begin

 // Select the panel kernel supported by this CPU.
 Kernel:=ScalarKernel;
 {$ifndef PasLLMHTDemucsScalar}
 {$ifdef cpuamd64}
 if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask))=
    (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask) then begin
  Kernel:=AVX2Kernel;
 end;
 {$endif}
 {$if defined(fpc) and defined(cpuaarch64)}
 Kernel:=NEONKernel;
 {$ifend}
 {$endif}

 // Allocate one packed panel per operand for the current depth block.
 SetLength(Left,((((aRows+PanelRows)-1) div PanelRows)*PanelRows)*min(DepthBlock,aInner));
 SetLength(Right,((((aCols+PanelColumns)-1) div PanelColumns)*PanelColumns)*min(DepthBlock,aInner));
 DepthStart:=0;

 while DepthStart<aInner do begin

  Depth:=min(DepthBlock,aInner-DepthStart);
  Pack(PPasLLMFloatArray(aLeft),aLeftStride,aRows,DepthStart,Depth,PanelRows,aTransposeLeft,Left);
  Pack(PPasLLMFloatArray(aRight),aRightStride,aCols,DepthStart,Depth,PanelColumns,not aTransposeRight,Right);
  Column:=0;

  while Column<aCols do begin

   Columns:=min(PanelColumns,aCols-Column);
   Row:=0;

   while Row<aRows do begin

    Rows:=min(PanelRows,aRows-Row);
    Kernel(@Left[Row*Depth],@Right[Column*Depth],@Product,Depth);

    for LocalRow:=0 to Rows-1 do begin

     Position:=((Row+LocalRow)*aOutputStride)+Column;

     // The first block initializes the output and later blocks add their partial products.
     if DepthStart=0 then begin
      Move(Product[LocalRow,0],PPasLLMFloatArray(aOutput)^[Position],Columns*SizeOf(TPasLLMFloat));
     end else begin
      for LocalColumn:=0 to Columns-1 do begin
       PPasLLMFloatArray(aOutput)^[Position+LocalColumn]:=PPasLLMFloatArray(aOutput)^[Position+LocalColumn]+
                                                          Product[LocalRow,LocalColumn];
      end;
     end;

    end;

    inc(Row,PanelRows);

   end;

   inc(Column,PanelColumns);

  end;

  inc(DepthStart,Depth);

 end;

end;

end.
